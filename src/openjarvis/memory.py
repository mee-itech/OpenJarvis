"""Small, local, persistent memory store backed by SQLite."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

MAX_MEMORY_CHARS = 2_000
MAX_RESULTS = 5
_WORD = re.compile(r"[\w]{2,}", re.UNICODE)
_SENSITIVE = re.compile(
    r"\b(?:api[_ -]?keys?|passwords?|passphrases?|access tokens?|refresh tokens?|"
    r"secret keys?|private keys?|credentials?)\b",
    re.IGNORECASE,
)
_STOP_WORDS = {
    "about", "after", "also", "are", "can", "could", "does", "from", "have",
    "into", "just", "like", "make", "more", "please", "that", "them", "then",
    "there", "this", "with", "would", "your", "what", "when", "where", "which",
}


@dataclass(frozen=True, slots=True)
class Memory:
    id: int
    content: str
    trusted: bool
    created_at: str
    updated_at: str


class MemoryStore:
    """Persist only explicitly requested facts, independently of Agent chat history."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY,
                    content TEXT NOT NULL,
                    trusted INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS memories_content_unique "
                "ON memories(content COLLATE NOCASE)"
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5.0)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def validate_content(content: str) -> str:
        value = " ".join(content.split())
        if not value:
            raise ValueError("Memory content cannot be empty.")
        if len(value) > MAX_MEMORY_CHARS:
            raise ValueError(f"Memory content must be at most {MAX_MEMORY_CHARS} characters.")
        if _SENSITIVE.search(value):
            raise ValueError("Memory cannot contain credentials, API keys, or secrets.")
        return value

    @staticmethod
    def _from_row(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"], content=row["content"], trusted=bool(row["trusted"]),
            created_at=row["created_at"], updated_at=row["updated_at"],
        )

    def add(self, content: str, *, trusted: bool = True) -> Memory:
        value = self.validate_content(content)
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM memories WHERE content = ? COLLATE NOCASE", (value,)
            ).fetchone()
            if existing:
                if not trusted and existing["trusted"]:
                    db.execute(
                        "UPDATE memories SET trusted = 0, updated_at = CURRENT_TIMESTAMP "
                        "WHERE id = ?",
                        (existing["id"],),
                    )
                    existing = db.execute(
                        "SELECT * FROM memories WHERE id = ?", (existing["id"],)
                    ).fetchone()
                return self._from_row(existing)
            cursor = db.execute(
                "INSERT INTO memories(content, trusted) VALUES (?, ?)",
                (value, int(trusted)),
            )
            row = db.execute("SELECT * FROM memories WHERE id = ?", (cursor.lastrowid,)).fetchone()
            return self._from_row(row)

    def search(self, query: str, *, limit: int = MAX_RESULTS) -> list[Memory]:
        words = list(dict.fromkeys(
            word.lower() for word in _WORD.findall(query) if word.lower() not in _STOP_WORDS
        ))
        if not words:
            return []
        terms = words[:12]
        conditions = " OR ".join("instr(lower(content), ?) > 0" for _ in terms)
        with self._connection() as db:
            rows = db.execute(
                f"SELECT * FROM memories WHERE {conditions} ORDER BY updated_at DESC, id DESC",
                tuple(terms),
            ).fetchall()
        scored = []
        for row in rows:
            content_words = set(_WORD.findall(row["content"].lower()))
            scored.append((sum(term in content_words for term in terms), row))
        scored = sorted(
            ((score, row) for score, row in scored if score),
            key=lambda pair: (pair[0], pair[1]["updated_at"], pair[1]["id"]),
            reverse=True,
        )
        return [
            self._from_row(row)
            for _, row in scored[: max(0, min(limit, MAX_RESULTS))]
        ]

    def get(self, memory_id: int) -> Memory | None:
        with self._connection() as db:
            row = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._from_row(row) if row else None

    def update(self, memory_id: int, content: str, *, trusted: bool = True) -> Memory | None:
        value = self.validate_content(content)
        with self._connection() as db:
            try:
                cursor = db.execute(
                    """UPDATE memories SET content = ?, trusted = ?, updated_at = CURRENT_TIMESTAMP
                       WHERE id = ?""",
                    (value, int(trusted), memory_id),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Another memory already has the same content.") from exc
            if cursor.rowcount == 0:
                return None
            row = db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._from_row(row)

    def delete(self, memory_id: int) -> bool:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cursor.rowcount > 0
