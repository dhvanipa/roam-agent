"""Reads a Roam JSON export into a flat, ordered list of blocks."""

from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
DAILY_TITLE = re.compile(rf"^({'|'.join(MONTHS)}) (\d{{1,2}})(?:st|nd|rd|th),? (\d{{4}})$")

ALIASED_REF = re.compile(r"\[([^\]]*)\]\(\(\(([\w-]+)\)\)\)")
EMBED = re.compile(r"\{\{(?:\[\[)?embed(?:-path|-children)?(?:\]\])?:\s*(\(\([\w-]+\)\))\s*\}\}")
BLOCK_REF = re.compile(r"\(\(([\w-]+)\)\)")
IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
UPLOAD = re.compile(r"https://firebasestorage\.googleapis\.com/\S+?(?=[\s)}\]]|$)")
CHECKBOX = re.compile(r"\{\{(?:\[\[)?(TODO|DONE)(?:\]\])?\}\}")

# A reference can point at a block that itself holds references.
MAX_REF_DEPTH = 3


class ExportError(Exception):
    """The file is not a Roam JSON export we can read."""


@dataclass
class Block:
    id: int
    uid: str
    page_id: int
    parent_id: int | None
    last_id: int  # last block nested under this one, or its own id
    depth: int
    date: str | None
    text: str
    path: str


@dataclass
class Page:
    id: int
    title: str
    date: str | None  # set only for daily pages


def load_export(path: Path) -> list[dict]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".json")]
            if len(names) != 1:
                raise ExportError(f"Expected one .json file inside {path.name}, found {len(names)}.")
            raw = archive.read(names[0])
    elif path.suffix == ".json":
        raw = path.read_bytes()
    else:
        raise ExportError(
            f"{path.name} is not a JSON export. In Roam, choose Export All and pick JSON."
        )
    try:
        pages = json.loads(raw)
    except ValueError as error:
        raise ExportError(f"{path.name} is not valid JSON: {error}") from error
    if not isinstance(pages, list) or not all(isinstance(p, dict) and "title" in p for p in pages):
        raise ExportError(f"{path.name} does not look like a Roam export (expected a list of pages).")
    return pages


def daily_date(title: str) -> str | None:
    """'January 1st, 2025' -> '2025-01-01'. Anything else -> None."""
    match = DAILY_TITLE.match(title)
    if not match:
        return None
    month, day, year = match.groups()
    try:
        return date(int(year), MONTHS.index(month) + 1, int(day)).isoformat()
    except ValueError:
        return None


def created_date(node: dict) -> str | None:
    stamp = node.get("create-time") or node.get("edit-time")
    if not stamp:
        return None
    return datetime.fromtimestamp(stamp / 1000).date().isoformat()


def clean(text: str, by_uid: dict[str, str], depth: int = 0) -> str:
    """Swaps Roam markup for plain text a model can read and quote."""

    def follow(match: re.Match) -> str:
        target = by_uid.get(match.group(1))
        if target is None or depth >= MAX_REF_DEPTH:
            return "(linked block)"
        return f'"{clean(target, by_uid, depth + 1)}"'

    text = ALIASED_REF.sub(r"\1", text)
    text = EMBED.sub(r"\1", text)
    text = BLOCK_REF.sub(follow, text)
    text = IMAGE.sub(lambda m: f"[image: {m.group(1)}]" if m.group(1) else "[image]", text)
    text = UPLOAD.sub("[file]", text)
    text = CHECKBOX.sub(lambda m: "[ ]" if m.group(1) == "TODO" else "[x]", text)
    return text.strip()


def shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def walk(nodes: list[dict]):
    """Yields every node under `nodes`, without recursion (Roam nests deeply)."""
    stack = list(reversed(nodes))
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.get("children") or []))


def flatten(export: list[dict]) -> tuple[list[Page], list[Block]]:
    """Numbers blocks in reading order: daily pages by date, then other pages by age."""
    by_uid = {
        node["uid"]: node.get("string") or ""
        for page in export
        for node in walk(page.get("children") or [])
        if node.get("uid")
    }

    def reading_order(page: dict):
        day = daily_date(page["title"])
        return (day is None, day or "", page.get("create-time") or page.get("edit-time") or 0)

    pages: list[Page] = []
    blocks: list[Block] = []
    for raw_page in sorted(export, key=reading_order):
        page = Page(len(pages) + 1, raw_page["title"], daily_date(raw_page["title"]))
        pages.append(page)
        fallback_date = page.date or created_date(raw_page)

        # Each entry is (node, parent block or None, depth). None marks "subtree finished".
        stack: list[tuple] = [(n, None, 0) for n in reversed(raw_page.get("children") or [])]
        while stack:
            node, parent, depth = stack.pop()
            if node is None:
                parent.last_id = len(blocks)
                continue
            if parent is None:
                path = page.title
            else:
                path = f"{parent.path} > {shorten(parent.text, 60)}" if parent.text else parent.path
            block = Block(
                id=len(blocks) + 1,
                uid=node.get("uid") or "",
                page_id=page.id,
                parent_id=parent.id if parent else None,
                last_id=len(blocks) + 1,
                depth=depth,
                date=page.date or created_date(node) or (parent.date if parent else fallback_date),
                text=clean(node.get("string") or "", by_uid),
                path=path,
            )
            blocks.append(block)
            stack.append((None, block, depth))
            stack.extend((n, block, depth + 1) for n in reversed(node.get("children") or []))
    return pages, blocks
