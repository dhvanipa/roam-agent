"""The SQLite index: keyword search, plus reading by page, block or date."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .roam import Block, Page

SCHEMA = """
CREATE TABLE pages (id INTEGER PRIMARY KEY, title TEXT NOT NULL, date TEXT);
CREATE TABLE blocks (
    id INTEGER PRIMARY KEY, uid TEXT, page_id INTEGER NOT NULL, parent_id INTEGER,
    last_id INTEGER NOT NULL, depth INTEGER NOT NULL, date TEXT, text TEXT NOT NULL, path TEXT NOT NULL
);
CREATE INDEX blocks_by_page ON blocks (page_id);
CREATE INDEX blocks_by_date ON blocks (date);
CREATE INDEX pages_by_title ON pages (title COLLATE NOCASE);
CREATE VIRTUAL TABLE search USING fts5 (
    text, path, content='blocks', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2'
);
"""

BLOCK_COLUMNS = """
    blocks.id, blocks.uid, blocks.page_id, blocks.parent_id, blocks.last_id, blocks.depth,
    blocks.date, blocks.text, blocks.path, pages.title AS page, pages.date AS page_date
"""

# A match in a block's own text counts for more than one in its page or parent names.
RANK = "bm25(search, 1.0, 0.4)"


class Store:
    def __init__(self, path: Path | str):
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS reading (key TEXT PRIMARY KEY, task TEXT, chosen TEXT, seconds REAL)"
        )

    def has_notes(self) -> bool:
        return bool(self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'blocks'").fetchone())

    def replace_notes(self, pages: list[Page], blocks: list[Block]) -> None:
        """Swaps in a new export. If anything fails, the old index stays as it was."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            for table in ("search", "blocks", "pages"):
                self.db.execute(f"DROP TABLE IF EXISTS {table}")
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    self.db.execute(statement)
            self.db.executemany(
                "INSERT INTO pages VALUES (?, ?, ?)", ((p.id, p.title, p.date) for p in pages)
            )
            self.db.executemany(
                "INSERT INTO blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (b.id, b.uid, b.page_id, b.parent_id, b.last_id, b.depth, b.date, b.text, b.path)
                    for b in blocks
                ),
            )
            self.db.execute("INSERT INTO search (search) VALUES ('rebuild')")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def search(
        self, query: str, since: str | None = None, until: str | None = None, limit: int = 15
    ) -> tuple[list[sqlite3.Row], int, bool]:
        """Returns (best matches, number of matches, whether every word had to match).

        Looks for blocks with every word first, and only then for blocks with any of them.
        """
        terms = search_terms(query)
        if not terms:
            return [], 0, True
        for joiner in (" AND ", " OR "):
            match = joiner.join(terms)
            where, values = date_filter(since, until)
            total = self.db.execute(
                f"SELECT count(*) FROM search JOIN blocks ON blocks.id = search.rowid "
                f"WHERE search MATCH ?{where}",
                [match, *values],
            ).fetchone()[0]
            if total or len(terms) == 1:
                break
        rows = self.db.execute(
            f"SELECT {BLOCK_COLUMNS} FROM search JOIN blocks ON blocks.id = search.rowid "
            f"JOIN pages ON pages.id = blocks.page_id "
            f"WHERE search MATCH ?{where} ORDER BY {RANK} LIMIT ?",
            [match, *values, limit],
        ).fetchall()
        return rows, total, joiner == " AND "

    def first_match(self, query: str, since=None, until=None) -> sqlite3.Row | None:
        """The earliest block containing every word, for 'when did I first…' questions."""
        terms = search_terms(query)
        if not terms:
            return None
        where, values = date_filter(since, until)
        return self.db.execute(
            f"SELECT {BLOCK_COLUMNS} FROM search JOIN blocks ON blocks.id = search.rowid "
            f"JOIN pages ON pages.id = blocks.page_id "
            f"WHERE search MATCH ?{where} AND blocks.date IS NOT NULL ORDER BY blocks.date, blocks.id LIMIT 1",
            [" AND ".join(terms), *values],
        ).fetchone()

    def block(self, block_id: int) -> sqlite3.Row | None:
        rows = self._blocks("blocks.id = ?", [block_id], keep_empty=True)
        return rows[0] if rows else None

    def page_blocks(self, title: str) -> list[sqlite3.Row]:
        return self._blocks("pages.title = ? COLLATE NOCASE", [title])

    def similar_titles(self, title: str, limit: int = 8) -> list[str]:
        words = [w for w in re.findall(r"\w+", title) if len(w) > 2] or [title]
        score = " + ".join("(title LIKE ?)" for _ in words)
        rows = self.db.execute(
            f"SELECT title FROM pages WHERE {score} > 0 ORDER BY {score} DESC, length(title) LIMIT ?",
            [f"%{w}%" for w in words] * 2 + [limit],
        )
        return [row["title"] for row in rows]

    def around(self, block_id: int, before: int = 10) -> list[sqlite3.Row]:
        """The block with its neighbours: everything under its parent, or near it on its page."""
        block = self.block(block_id)
        if block is None:
            return []
        if block["parent_id"]:
            parent = self.block(block["parent_id"])
            first, last = max(parent["id"], block_id - before), parent["last_id"]
        else:
            first, last = block_id - before, max(block["last_id"], block_id + before)
        return self._blocks(
            "blocks.page_id = ? AND blocks.id BETWEEN ? AND ?", [block["page_id"], first, last]
        )

    def between(self, since: str | None, until: str | None) -> list[sqlite3.Row]:
        where, values = date_filter(since, until)
        return self._blocks(f"1 {where}", values)

    def by_month(self, since: str | None = None, until: str | None = None) -> list[sqlite3.Row]:
        """Every block, grouped by month. Undated blocks come last."""
        where, values = date_filter(since, until)
        return self._blocks(
            f"1 {where}", values, order="blocks.date IS NULL, substr(blocks.date, 1, 7), blocks.id"
        )

    def stats(self) -> sqlite3.Row:
        return self.db.execute(
            "SELECT (SELECT count(*) FROM pages) AS pages, count(*) AS blocks, "
            "min(date) AS first, max(date) AS last, sum(length(text)) AS characters "
            "FROM blocks WHERE text != ''"
        ).fetchone()

    def _blocks(self, where, values, order="blocks.id", keep_empty=False) -> list[sqlite3.Row]:
        empty = "" if keep_empty else " AND blocks.text != ''"
        return self.db.execute(
            f"SELECT {BLOCK_COLUMNS} FROM blocks JOIN pages ON pages.id = blocks.page_id "
            f"WHERE {where}{empty} ORDER BY {order}",
            values,
        ).fetchall()


def date_filter(since: str | None, until: str | None) -> tuple[str, list[str]]:
    where, values = "", []
    if since:
        where += " AND blocks.date >= ?"
        values.append(since)
    if until:
        where += " AND blocks.date <= ?"
        values.append(until)
    return where, values


def search_terms(query: str) -> list[str]:
    """Turns free text into safe FTS5 terms: "exact phrases", word and prefix*."""
    terms = []
    for phrase, word, star in re.findall(r'"([^"]+)"|([\w\'’-]+)(\*?)', query):
        text = phrase or word
        if text in ("AND", "OR", "NOT") or not re.search(r"\w", text):
            continue
        terms.append(f'"{text}"' + ("*" if star else ""))
    return terms
