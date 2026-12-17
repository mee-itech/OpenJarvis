"""Persistent conversation storage, kept separate from long-term memory."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .llm.base import Message, ToolCall

DEFAULT_TITLE = "New conversation"
MAX_TITLE_CHARS = 120
AUTO_TITLE_CHARS = 64


@dataclass(frozen=True, slots=True)
class ConversationSummary:
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


@dataclass(frozen=True, slots=True)
class StoredMessage:
    sequence: int
    message: Message
    created_at: str


class ConversationStore:
    """Store complete Agent messages and conversation metadata in local SQLite."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    custom_title INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    sequence INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT,
                    tool_calls TEXT NOT NULL DEFAULT '[]',
                    tool_call_id TEXT,
                    name TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(conversation_id, sequence)
                )"""
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS conversation_updated_idx "
                "ON conversations(updated_at DESC)"
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10.0)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        db = self._connect()
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, title: str | None = None) -> ConversationSummary:
        conversation_id = uuid.uuid4().hex
        normalized_title = self._validate_title(title) if title else DEFAULT_TITLE
        custom = int(title is not None)
        with self._connection() as db:
            db.execute(
                "INSERT INTO conversations(id, title, custom_title) VALUES (?, ?, ?)",
                (conversation_id, normalized_title, custom),
            )
        result = self.get(conversation_id)
        assert result is not None
        return result

    def get(self, conversation_id: str) -> ConversationSummary | None:
        with self._connection() as db:
            row = db.execute(
                """SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) AS message_count
                   FROM conversations AS c
                   LEFT JOIN conversation_messages AS m ON m.conversation_id = c.id
                   WHERE c.id = ?
                   GROUP BY c.id""",
                (conversation_id,),
            ).fetchone()
        return self._summary(row) if row else None

    def list_conversations(self, *, include_empty: bool = False) -> list[ConversationSummary]:
        query = """SELECT c.id, c.title, c.created_at, c.updated_at, COUNT(m.id) AS message_count
                   FROM conversations AS c
                   LEFT JOIN conversation_messages AS m ON m.conversation_id = c.id
                   GROUP BY c.id"""
        if not include_empty:
            query += " HAVING COUNT(m.id) > 0"
        query += " ORDER BY c.updated_at DESC, c.created_at DESC, c.id"
        with self._connection() as db:
            rows = db.execute(query).fetchall()
        return [self._summary(row) for row in rows]

    @staticmethod
    def _summary(row: sqlite3.Row) -> ConversationSummary:
        return ConversationSummary(
            id=row["id"], title=row["title"], created_at=row["created_at"],
            updated_at=row["updated_at"], message_count=row["message_count"],
        )

    @staticmethod
    def _serialize_tool_calls(message: Message) -> str:
        return json.dumps(
            [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in message.tool_calls
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def append(self, conversation_id: str, sequence: int, message: Message) -> StoredMessage:
        tool_calls = self._serialize_tool_calls(message)
        with self._connection() as db:
            cursor = db.execute(
                """INSERT OR IGNORE INTO conversation_messages(
                    conversation_id, sequence, role, content, tool_calls, tool_call_id, name
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    conversation_id, sequence, message.role, message.content, tool_calls,
                    message.tool_call_id, message.name,
                ),
            )
            row = db.execute(
                """SELECT sequence, role, content, tool_calls, tool_call_id, name, created_at
                   FROM conversation_messages WHERE conversation_id = ? AND sequence = ?""",
                (conversation_id, sequence),
            ).fetchone()
            if row is None:
                raise KeyError(f"No conversation exists with ID {conversation_id!r}.")
            if cursor.rowcount == 0 and not self._same_message(row, message, tool_calls):
                raise ValueError(
                    f"Conversation {conversation_id!r} already has different message "
                    f"sequence {sequence}."
                )
            if cursor.rowcount:
                if sequence == 0 and message.role == "user":
                    title = self._auto_title(message.content or "")
                    db.execute(
                        """UPDATE conversations SET title = ?, updated_at = CURRENT_TIMESTAMP
                           WHERE id = ? AND custom_title = 0""",
                        (title, conversation_id),
                    )
                else:
                    db.execute(
                        "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (conversation_id,),
                    )
        return self._stored_message(row)

    @staticmethod
    def _same_message(row: sqlite3.Row, message: Message, tool_calls: str) -> bool:
        return (
            row["role"] == message.role
            and row["content"] == message.content
            and row["tool_calls"] == tool_calls
            and row["tool_call_id"] == message.tool_call_id
            and row["name"] == message.name
        )

    def messages(self, conversation_id: str) -> list[StoredMessage]:
        with self._connection() as db:
            exists = db.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"No conversation exists with ID {conversation_id!r}.")
            rows = db.execute(
                """SELECT sequence, role, content, tool_calls, tool_call_id, name, created_at
                   FROM conversation_messages WHERE conversation_id = ? ORDER BY sequence""",
                (conversation_id,),
            ).fetchall()
        return [self._stored_message(row) for row in rows]

    @staticmethod
    def _stored_message(row: sqlite3.Row) -> StoredMessage:
        calls = [ToolCall(**value) for value in json.loads(row["tool_calls"])]
        message = Message(
            role=row["role"], content=row["content"], tool_calls=calls,
            tool_call_id=row["tool_call_id"], name=row["name"],
        )
        return StoredMessage(
            sequence=row["sequence"], message=message, created_at=row["created_at"]
        )

    def next_sequence(self, conversation_id: str) -> int:
        with self._connection() as db:
            row = db.execute(
                "SELECT COALESCE(MAX(sequence) + 1, 0) FROM conversation_messages "
                "WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            exists = db.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        if exists is None:
            raise KeyError(f"No conversation exists with ID {conversation_id!r}.")
        return int(row[0])

    def rename(self, conversation_id: str, title: str) -> ConversationSummary | None:
        normalized_title = self._validate_title(title)
        with self._connection() as db:
            cursor = db.execute(
                """UPDATE conversations SET title = ?, custom_title = 1,
                   updated_at = CURRENT_TIMESTAMP WHERE id = ?""",
                (normalized_title, conversation_id),
            )
            if cursor.rowcount == 0:
                return None
        return self.get(conversation_id)

    def delete(self, conversation_id: str) -> bool:
        with self._connection() as db:
            cursor = db.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        return cursor.rowcount > 0

    @staticmethod
    def _validate_title(title: str) -> str:
        normalized = " ".join(title.split())
        if not normalized:
            raise ValueError("Conversation title cannot be empty.")
        if len(normalized) > MAX_TITLE_CHARS:
            raise ValueError(f"Conversation title must be at most {MAX_TITLE_CHARS} characters.")
        return normalized

    @staticmethod
    def _auto_title(text: str) -> str:
        normalized = " ".join(text.split())
        if len(normalized) > AUTO_TITLE_CHARS:
            return normalized[: AUTO_TITLE_CHARS - 1].rstrip() + "…"
        return normalized or DEFAULT_TITLE
