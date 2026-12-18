"""Reads every note in a date range, for questions that search can't answer.

Search only finds words you think to look for. Broad questions ("how have I changed?") need the
whole record, which is too big for one prompt. So:

1. Sort: a model goes through everything in small parts and marks the notes that are personal
   rather than routine. This doesn't depend on the question, so it happens once and is saved.
2. Pick: if the personal notes are still too many for one prompt, a model goes through those
   with the question in mind and rates them.

The model only ever returns note numbers. The text is copied from the index, so a quote can't be
made up.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass

from .ollama import Ollama, PromptTooLong
from .render import outline
from .roam import daily_date, shorten
from .store import Store

READER_MODEL = "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL"  # fits a 16 GB GPU. See MODELS.md
READER_CONTEXT = 16384
MAX_NOTE_CHARS = 500
TIME_RANGE = re.compile(r"^\d{1,2}:\d{2}\s*[-–—]\s*\d{1,2}:\d{2}\s*:?\s*")


@dataclass(frozen=True)
class Task:
    """One kind of reading: what to tell the model and the shape of its reply."""

    name: str
    system: str
    schema: dict
    part_chars: int
    first_guess_seconds: float  # per part, until some have been timed on this machine


# Wording and part size were chosen by measuring with tests/sweep_quality.py. Two things mattered:
# - Not mentioning the question. Asked to find notes relevant to "how might I want to have grown?",
#   the same model missed about a quarter of the planted events, even the most important ones.
# - Short parts. At 12,000 characters it found as much, but with over ten times the noise.
SORT = Task(
    name="sorting",
    part_chars=5000,
    first_guess_seconds=2,
    schema={
        "type": "object",
        "properties": {"personal": {"type": "array", "items": {"type": "string"}, "maxItems": 80}},
        "required": ["personal"],
    },
    system="""You sort a person's private notes into personal and routine.

Each note starts with its id, like [b12]. Indented notes belong to the note above them.

A note is personal if it says something about the person or their life: a feeling, a want or goal, a worry, a decision, a regret, a habit they are trying to keep or break, something they noticed about themselves, how things are going with a friend, partner or family member, health, a loss, a milestone, or something they tried or made for the first time.

A note is routine if it only records a task, a meeting, work, a chore, an errand, a meal, the weather or a schedule, or if it is copied from a book or article.

Short notes can be personal too. If a note is both, it is personal.

Go through every note from first to last and return the ids of all the personal ones. If there are none, return an empty list.""",
)

PICK = Task(
    name="picking",
    part_chars=12000,
    first_guess_seconds=20,
    schema={
        "type": "object",
        "properties": {
            "notes": {
                "type": "array",
                "maxItems": 60,
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "importance": {"type": "integer", "minimum": 1, "maximum": 5},
                    },
                    "required": ["id", "importance"],
                },
            }
        },
        "required": ["notes"],
    },
    system="""You are reading one part of a person's private notes, looking for evidence that helps answer a question. Someone else will combine the evidence from all parts, so do not answer the question yourself.

Each note starts with its id, like [b12]. Indented notes belong to the note above them.

Go through every note from first to last. Return the id of each note that could help, with its importance: 5 if leaving it out would make the answer wrong or incomplete, 4 if it is clear evidence, 3 if it only hints at something. For a broad question about the person, notes that show what they wanted, felt, chose, lost or did all help, even if they share no words with the question. If nothing helps, return an empty list.""",
)


@dataclass
class Note:
    id: int
    date: str | None
    page: str
    above: str  # the notes it sits under
    text: str
    importance: int = 0

    def __str__(self) -> str:
        where = "" if daily_date(self.page) else f', on "{self.page}"'
        under = f', under "{self.above}"' if self.above else ""
        return f'[b{self.id}] {self.date or "no date"}{where}{under}: "{self.text}"'


@dataclass
class Part:
    label: str
    rows: list[dict]
    text: str


@dataclass
class Result:
    notes: list[Note]
    unread: list[str]  # parts the model failed on


def all_parts(store: Store, since: str | None, until: str | None, task: Task) -> list[Part]:
    """Every note in the period, in parts that never cross a month."""
    months = defaultdict(list)
    for row in store.by_month(since, until):
        months[(row["date"] or "no date")[:7]].append(row)
    return [p for month, rows in months.items() for p in split(month, merge_repeats(rows), task.part_chars)]


def parts_of(store: Store, notes: list[Note], task: Task) -> list[Part]:
    """Just these notes, in parts."""
    rows = [dict(store.block(note.id)) for note in sorted(notes, key=lambda n: (n.date or "9999", n.id))]
    return [
        Part(f"{part.rows[0]['date'] or 'no date'} to {part.rows[-1]['date'] or 'no date'}", part.rows, part.text)
        for part in split("", rows, task.part_chars)
    ]


def merge_repeats(rows: list) -> list[dict]:
    """Shows a line that recurs within a month once, with a count.

    Journals are full of routine ("08:30 - 09:10: breakfast") that drowns out everything else.
    """
    first: dict[tuple, dict] = {}
    kept = []
    for row in rows:
        row = {**dict(row), "repeats": 1}
        if row["last_id"] == row["id"]:  # only notes with nothing under them
            above = above_of(row) if row["page_date"] else row["path"]
            key = (above, TIME_RANGE.sub("", row["text"]).casefold())
            if key in first:
                first[key]["repeats"] += 1
                continue
            first[key] = row
        kept.append(row)
    return kept


def above_of(row) -> str:
    return row["path"][len(row["page"]):].lstrip(" >")


def split(label: str, rows: list[dict], part_chars: int) -> list[Part]:
    pieces = []
    for row in rows:
        # A very long note is read in pieces rather than cut off.
        size = part_chars // 2
        for start in range(0, len(row["text"]), size):
            pieces.append({**row, "text": row["text"][start : start + size]})
    parts = []
    while pieces:
        # Numbered from 1 in each part. That way a new export, which renumbers everything,
        # still matches the saved work for months that haven't changed.
        view = outline(pieces, part_chars, number_from_one=True)
        parts.append(Part(label, pieces[: len(view.ids)], view.text))
        pieces = pieces[len(view.ids):]
    return parts


def build_request(task: Task, part: Part, question: str) -> list[dict]:
    content = f"Notes from {part.label}:\n\n{part.text}"
    if question:
        content = f"Question: {question}\n\n{content}\n\nQuestion again: {question}"
    return [{"role": "system", "content": task.system}, {"role": "user", "content": content}]


def cache_key(model: str, messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps([model, messages]).encode()).hexdigest()


def estimate_seconds(store: Store, reader: Ollama, task: Task, parts: list[Part], question: str = "") -> float:
    """Time still needed, skipping parts already read."""
    done = {row["key"] for row in store.db.execute("SELECT key FROM reading")}
    left = sum(cache_key(reader.model, build_request(task, p, question)) not in done for p in parts)
    # Only recent parts, because older ones may have been read by a faster or slower model.
    average = store.db.execute(
        "SELECT avg(seconds) FROM (SELECT seconds FROM reading WHERE task = ? ORDER BY rowid DESC LIMIT 50)",
        [task.name],
    ).fetchone()[0]
    return left * (average or task.first_guess_seconds)


def read(store: Store, reader: Ollama, task: Task, parts: list[Part], question="", say=lambda text: None) -> Result:
    """Goes through the parts and returns the notes the model chose."""
    notes: dict[int, Note] = {}
    unread = []
    for number, part in enumerate(parts, 1):
        say(f"{task.name} {part.label} (part {number} of {len(parts)}), {len(notes)} notes so far")
        chosen = read_part(store, reader, task, part, question)
        if chosen is None:
            unread.append(part.label)
            continue
        for row, importance in chosen:
            if row["id"] not in notes or importance > notes[row["id"]].importance:
                text = shorten(row["text"], MAX_NOTE_CHARS)
                notes[row["id"]] = Note(
                    row["id"], row["date"], row["page"], above_of(row), text, importance
                )
    return Result(list(notes.values()), unread)


def read_part(store: Store, reader: Ollama, task: Task, part: Part, question: str) -> list[tuple[dict, int]] | None:
    """(note, importance) for each note chosen, or None if the model couldn't read this part."""
    messages = build_request(task, part, question)
    key = cache_key(reader.model, messages)
    saved = store.db.execute("SELECT chosen FROM reading WHERE key = ?", [key]).fetchone()
    if saved:
        chosen = json.loads(saved["chosen"])
    else:
        started = time.monotonic()
        try:
            chosen = ask(reader, task, messages)
        except PromptTooLong:
            # Text with many tokens per character, such as code or Japanese.
            if len(part.text) < 100:
                return None
            halves = split(part.label, part.rows, len(part.text) // 2)
            results = [read_part(store, reader, task, half, question) for half in halves]
            return None if None in results else [item for result in results for item in result]
        if chosen is None:
            return None
        store.db.execute(
            "INSERT OR REPLACE INTO reading VALUES (?, ?, ?, ?)",
            [key, task.name, json.dumps(chosen), time.monotonic() - started],
        )
    # Numbers that aren't in this part are ignored.
    return [(part.rows[n - 1], importance) for n, importance in chosen if 1 <= n <= len(part.rows)]


def ask(reader: Ollama, task: Task, messages: list[dict]) -> list[tuple[int, int]] | None:
    for temperature in (0, 0.7):  # at 0, a second try would fail in the same way
        reply = reader.chat(
            messages, schema=task.schema, effort=False, max_tokens=3000, temperature=temperature
        )
        try:
            data = json.loads(reply.text)
            if task is SORT:
                return [(note_number(item), 0) for item in data["personal"]]
            return [(note_number(item["id"]), int(item["importance"])) for item in data["notes"]]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def note_number(text: str) -> int:
    return int(re.search(r"\d+", text).group())


def choose(notes: list[Note], max_chars: int) -> list[Note]:
    """Fits notes into max_chars, taking each month's most important note in turn.

    Going month by month keeps one busy stretch from crowding out the rest of the years.
    """
    months = defaultdict(list)
    for note in notes:
        months[(note.date or "")[:7]].append(note)
    queues = [sorted(group, key=lambda n: -n.importance) for group in months.values()]

    chosen, used = [], 0
    for turn in range(max(map(len, queues), default=0)):
        for note in sorted((q[turn] for q in queues if turn < len(q)), key=lambda n: -n.importance):
            size = len(str(note)) + 1
            if used + size <= max_chars:
                chosen.append(note)
                used += size
    return sorted(chosen, key=lambda n: (n.date or "9999", n.id))
