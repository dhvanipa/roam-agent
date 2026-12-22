"""Ask questions about your Roam notes. Everything runs on this machine."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import textwrap
from datetime import date, datetime
from pathlib import Path

from .agent import WRITER_CONTEXT, WRITER_MODEL, Agent, Answer
from .ollama import ModelError, NotPrivate, Ollama
from .render import cited_ids, quotes_with_ids, roam_refs, squash, trim_citations
from .roam import ExportError, flatten, load_export, shorten
from .store import Store
from .sweep import READER_CONTEXT, READER_MODEL, SORT, all_parts, estimate_seconds, read

DATA = Path(__file__).resolve().parent.parent / "data"
ASK_BEFORE_SECONDS = 120


def main(argv: list[str] | None = None) -> int:
    os.umask(0o077)  # everything written here is private to this user
    args = parse(argv)
    try:
        return args.run(args)
    except (ExportError, ModelError, NotPrivate, FileNotFoundError) as error:
        clear_status()
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        clear_status()
        print("Stopped. A sweep keeps what it has read, so the same command picks up from there.", file=sys.stderr)
        return 130


def parse(argv):
    parser = argparse.ArgumentParser(prog="python3 -m src", description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="folder for the index and answers")
    commands = parser.add_subparsers(required=True, metavar="command")

    add = commands.add_parser("import", help="build the index from a Roam JSON export")
    add.add_argument("export", type=Path, help=".json file, or the .zip Roam gives you")
    add.set_defaults(run=run_import)

    find = commands.add_parser("search", help="keyword search only, no model")
    find.add_argument("query")
    dates(find)
    find.set_defaults(run=run_search)

    for name, run, text in (
        ("prepare", run_prepare, "sort notes into personal and routine, so sweeps are quick"),
        ("ask", run_ask, "ask anything; the agent picks how to look"),
        ("sweep", run_sweep, "read everything in a period, then answer"),
        ("check", run_check, "ask a file of questions and compare with known answers"),
    ):
        command = commands.add_parser(name, help=text)
        if name == "check":
            command.add_argument("questions", type=Path)
        elif name != "prepare":
            command.add_argument("question")
        command.add_argument("--model", default="gpt-oss:20b", help="searches, and answers `ask`")
        command.add_argument("--reader", default=READER_MODEL, help="reads your notes for a sweep")
        command.add_argument("--writer", default=WRITER_MODEL, help="writes the answer to a sweep")
        command.add_argument("--context", type=int, default=65536, help="context window in tokens")
        command.add_argument("--ollama", default="http://127.0.0.1:11434", help="must be on this machine")
        if name == "sweep":
            dates(command)
            command.add_argument(
                "--everything", action="store_true", help="include routine notes, such as work or reading (slow)"
            )
        command.set_defaults(run=run)
    return parser.parse_args(argv)


def dates(command):
    def day(text):
        return date.fromisoformat(text).isoformat()

    command.add_argument("--since", type=day, help="YYYY-MM-DD")
    command.add_argument("--until", type=day, help="YYYY-MM-DD")


def run_import(args) -> int:
    pages, blocks = flatten(load_export(args.export))
    args.data.mkdir(parents=True, exist_ok=True)
    store = Store(args.data / "notes.db")
    store.replace_notes(pages, blocks)
    stats = store.stats()
    parts = all_parts(store, None, None, SORT)
    seconds = estimate_seconds(store, Ollama(READER_MODEL), SORT, parts)
    print(f"Imported {stats['pages']:,} pages and {stats['blocks']:,} notes, {stats['first']} to {stats['last']}.")
    print(f"That is about {sum(len(part.text) for part in parts) / 3.6e6:.1f} million tokens of text, with repeated lines merged.")
    if seconds:
        print(f"Next, run `python3 -m src prepare`. It will take very roughly {duration(seconds)}.")
    return 0


def open_store(args) -> Store:
    path = args.data / "notes.db"
    store = Store(path) if path.exists() else None
    if store is None or not store.has_notes():
        raise FileNotFoundError("No notes yet. Run: python3 -m src import your-export.json")
    return store


def open_agent(args) -> Agent:
    store = open_store(args)
    llm = Ollama(args.model, args.ollama, args.context)
    reader = Ollama(args.reader, args.ollama, READER_CONTEXT)
    writer = Ollama(args.writer, args.ollama, WRITER_CONTEXT)
    for model in (llm, reader, writer):
        model.check_model()
    return Agent(store, llm, reader, writer, say=status, approve_sweep=approve)


def run_prepare(args) -> int:
    agent = open_agent(args)
    parts = all_parts(agent.store, None, None, SORT)
    status(f"About {duration(estimate_seconds(agent.store, agent.reader, SORT, parts))} to go. Ctrl-C is safe.", keep=True)
    result = read(agent.store, agent.reader, SORT, parts, say=status)
    clear_status()
    print(f"Found {len(result.notes):,} personal notes.")
    if result.unread:
        print(f"Could not read parts of: {', '.join(dict.fromkeys(result.unread))}. Run this again to retry.")
    return 0


def run_search(args) -> int:
    rows, total, all_words = open_store(args).search(args.query, args.since, args.until, limit=20)
    print(f"{total} notes match{'' if all_words else ' at least one word'}.\n")
    for row in rows:
        print(f"{row['date'] or 'no date'}  {shorten(row['path'], 90)}\n    {shorten(row['text'], 200)}\n")
    return 0


def run_ask(args) -> int:
    agent = open_agent(args)
    finish(args, agent, args.question, agent.ask(args.question))
    return 0


def run_sweep(args) -> int:
    agent = open_agent(args)

    def announce(what: str, seconds: float) -> bool:
        status(f"{what} should take about {duration(seconds)}. Ctrl-C is safe.", keep=True)
        return True

    agent.approve_sweep = announce
    finish(args, agent, args.question, agent.sweep(args.question, args.since, args.until, args.everything))
    return 0


def run_check(args) -> int:
    """Each line of the file: {"question": "...", "expect": ["what the answer must contain"]}

    The expected texts are regular expressions, and ignore case.
    """
    cases = [json.loads(line) for line in args.questions.read_text().splitlines() if line.strip()]
    agent = open_agent(args)
    agent.approve_sweep = lambda what, seconds: True
    passed = 0
    for case in cases:
        agent.seen = set()
        answer = agent.ask(case["question"])
        clear_status()
        text = " ".join(answer.text.split())  # models like to write unusual spaces
        missing = [want for want in case["expect"] if not re.search(want, text, re.IGNORECASE)]
        _, bad = sources(agent.store, answer)
        passed += not missing
        print(f"{'pass' if not missing else 'FAIL'}  {case['question']}")
        if missing:
            print(f"      missing {missing} in: {shorten(answer.text, 300)}")
        if bad:
            print(f"      cites notes it was never shown: {bad}")
    print(f"\n{passed} of {len(cases)} passed.")
    return 0 if passed == len(cases) else 1


def finish(args, agent: Agent, question: str, answer: Answer) -> None:
    clear_status()
    answer.text = trim_citations(answer.text)
    listing, bad = sources(agent.store, answer)
    # The model cites our own numbers, which mean nothing in Roam and change with every import.
    uids = {n: agent.store.block(n)["uid"] for n in cited_ids(answer.text) if n not in bad}
    text = roam_refs(answer.text, uids) + ("\n\nSources\n" + "\n".join(listing) if listing else "\n\nNo sources cited.")
    if bad:
        text += "\n\nWarning: it also cites notes it was never shown: " + ", ".join(f"b{n}" for n in bad)
    misquoted = misquotes(agent.store, answer.text)
    if misquoted:
        text += "\n\nWarning: these words are not in the notes cited for them:\n" + roam_refs("\n".join(misquoted), uids)
    print("\n" + text)

    folder = args.data / "answers"
    folder.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:50]
    path = folder / f"{datetime.now():%Y-%m-%d-%H%M%S}-{slug}.md"
    path.write_text(f"# {question}\n\n{text}\n")
    print(f"\nSaved to {path}")


def sources(store: Store, answer: Answer) -> tuple[list[str], list[int]]:
    """Looks up every citation, so you can check a claim against your own words."""
    listing, bad = [], []
    for number in cited_ids(answer.text):
        row = store.block(number)
        if row is None or number not in answer.seen:
            bad.append(number)
            continue
        ref = f"(({row['uid']}))" if row["uid"] else f"b{number}"
        listing.append(f"- {ref}: {row['date'] or 'no date'}, {shorten(row['path'], 80)}")
        listing.append(textwrap.indent(shorten(row["text"], 200), "    "))
    return listing, bad


def misquotes(store: Store, text: str) -> list[str]:
    wrong = []
    for quote, ids in quotes_with_ids(text):
        notes = [row for row in map(store.block, ids) if row]
        if notes and not any(squash(quote) in squash(row["path"] + " " + row["text"]) for row in notes):
            wrong.append(f'- "{quote}" ({", ".join(f"b{n}" for n in ids)})')
    return wrong


def approve(what: str, seconds: float) -> bool:
    if seconds < ASK_BEFORE_SECONDS or not sys.stdin.isatty():
        return True
    clear_status()
    reply = input(f"{what} should take about {duration(seconds)}. Go ahead? [Y/n] ")
    return reply.strip().lower() in ("", "y", "yes")


def duration(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, round(seconds))} seconds"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} minutes"
    return f"{seconds / 3600:.1f} hours"


def status(text: str, keep: bool = False) -> None:
    """Shows progress on one line that gets overwritten."""
    if sys.stderr.isatty():
        print(f"\r\033[K{shorten(text, 110)}", end="\n" if keep else "", file=sys.stderr, flush=True)
    else:
        print(text, file=sys.stderr, flush=True)


def clear_status() -> None:
    if sys.stderr.isatty():
        print("\r\033[K", end="", file=sys.stderr, flush=True)
