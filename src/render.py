"""Lays blocks out as an outline, each line starting with an id the model can cite."""

from __future__ import annotations

import re
from dataclasses import dataclass

CITATION = re.compile(r"\bb(\d+)\b")


@dataclass
class Outline:
    text: str
    ids: list[int]  # blocks that fitted
    left_over: int  # blocks that did not


def outline(rows, max_chars: int, number_from_one: bool = False) -> Outline:
    lines: list[str] = []
    ids: list[int] = []
    shown: set[int] = set()
    used = 0
    page_id = day = None

    for row in rows:
        new = []
        announced = None
        if row["page_id"] != page_id:
            page_id, day = row["page_id"], row["page_date"]
            title = row["page"]
            new.append(f"\n## {title} ({day})" if day else f"\n## {title}")
        if row["date"] != day:
            day = row["date"]
            new.append(f"({day or 'no date'})")
        if row["parent_id"] and row["parent_id"] not in shown:
            # The parent is out of view, so name it: "Yes" means little on its own.
            above = row["path"][len(row["page"]):].lstrip(" >")
            if above:
                new.append(f"{'  ' * (row['depth'] - 1)}(under: {above})")
            announced = row["parent_id"]
        number = len(ids) + 1 if number_from_one else row["id"]
        repeats = row["repeats"] if "repeats" in row.keys() else 1
        times = f" (×{repeats} this month)" if repeats > 1 else ""
        new.append(f"{'  ' * row['depth']}[b{number}] {row['text']}{times}")

        size = sum(len(line) + 1 for line in new)
        if used + size > max_chars:
            if ids:
                break
            new[-1] = new[-1][: max(max_chars - size + len(new[-1]), 200)] + " …(cut)"
        lines += new
        used += size
        ids.append(row["id"])
        shown.update({row["id"], announced})
    return Outline("\n".join(lines).strip(), ids, len(rows) - len(ids))


BRACKETS = r"[\[【(]([^\[\]【】()]*)[\]】)]"
QUOTED = re.compile(r'["“]([^"“”\n]{3,})["”]([^"“”\n]{0,80}?)' + BRACKETS)


def squash(text: str) -> str:
    """Letters and digits only, so punctuation or curly quotes don't fail a true quote."""
    return re.sub(r"[\W_]+", "", text.casefold())


def quotes_with_ids(text: str) -> list[tuple[str, list[int]]]:
    """Each "quoted phrase" that is followed by a citation, with the ids it cites."""
    found = []
    for quote, _, group in QUOTED.findall(text):
        ids = [int(n) for n in CITATION.findall(group)]
        if ids:
            found.append((quote, ids))
    return found


def trim_citations(text: str, most: int = 4) -> str:
    """[b1, b2, … b60] -> [b1, b2, b3, b4 and 56 more]"""

    def trim(match: re.Match) -> str:
        ids = re.findall(r"\bb\d+\b", match.group(1))
        if len(ids) <= most:
            return match.group()
        return f"[{', '.join(ids[:most])} and {len(ids) - most} more]"

    return re.sub(BRACKETS, trim, text)


def roam_refs(text: str, uids: dict[int, str]) -> str:
    """[b12, b40] -> [((AbC123xyz)), ((dEf456uvw))], which can be pasted into Roam.

    Numbers that aren't in `uids` stay as they are.
    """

    def ref(match: re.Match) -> str:
        uid = uids.get(int(match.group(1)))
        return f"(({uid}))" if uid else match.group()

    def swap(match: re.Match) -> str:
        inside = CITATION.sub(ref, match.group(1))
        return match.group() if inside == match.group(1) else f"[{inside}]"

    return re.sub(BRACKETS, swap, text)


def cited_ids(text: str) -> list[int]:
    """Ids cited in square (or similar) brackets, in order, without repeats."""
    found = []
    for group in re.findall(BRACKETS, text):
        found += [int(n) for n in CITATION.findall(group)]
    return list(dict.fromkeys(found))
