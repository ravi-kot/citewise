"""Chats, projects and messages (one SQLite file in .citewise/)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:16]}"


class ChatStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    project_id TEXT REFERENCES projects(id) ON DELETE SET NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    summary_upto TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, created_at);
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        try:
            with db:
                yield db
        finally:
            db.close()

    # --- projects -------------------------------------------------------------------
    def create_project(self, name: str) -> dict[str, Any]:
        project = {"id": _id("prj"), "name": name.strip()[:120] or "New project", "created_at": _now()}
        with self._connect() as db:
            db.execute("INSERT INTO projects(id, name, created_at) VALUES (:id, :name, :created_at)", project)
        return project

    def rename_project(self, project_id: str, name: str) -> bool:
        with self._connect() as db:
            return db.execute("UPDATE projects SET name=? WHERE id=?", (name.strip()[:120], project_id)).rowcount == 1

    def delete_project(self, project_id: str) -> bool:
        """Chats in the project are kept and move back to the main list."""
        with self._connect() as db:
            db.execute("UPDATE chats SET project_id=NULL WHERE project_id=?", (project_id,))
            return db.execute("DELETE FROM projects WHERE id=?", (project_id,)).rowcount == 1

    def list_projects(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM projects ORDER BY created_at")]

    # --- chats ----------------------------------------------------------------------
    def create_chat(self, project_id: str | None = None, title: str = "New chat") -> dict[str, Any]:
        now = _now()
        chat = {
            "id": _id("chat"),
            "project_id": project_id or None,
            "title": title,
            "created_at": now,
            "updated_at": now,
        }
        with self._connect() as db:
            db.execute(
                "INSERT INTO chats(id, project_id, title, created_at, updated_at) VALUES (:id, :project_id, :title, :created_at, :updated_at)",
                chat,
            )
        return chat

    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
        return dict(row) if row else None

    def list_chats(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM chats ORDER BY updated_at DESC")]

    def update_chat(self, chat_id: str, *, title: str | None = None, project_id: str | None | bool = False) -> bool:
        """``project_id=None`` removes the chat from its project; ``False`` leaves it unchanged."""
        sets, values = [], []
        if title is not None:
            sets.append("title=?")
            values.append(title.strip()[:120] or "New chat")
        if project_id is not False:
            sets.append("project_id=?")
            values.append(project_id or None)
        if not sets:
            return self.get_chat(chat_id) is not None
        with self._connect() as db:
            return db.execute(f"UPDATE chats SET {', '.join(sets)} WHERE id=?", (*values, chat_id)).rowcount == 1

    def set_summary(self, chat_id: str, summary: str, upto_message_id: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE chats SET summary=?, summary_upto=? WHERE id=?", (summary, upto_message_id, chat_id))

    def delete_chat(self, chat_id: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM chats WHERE id=?", (chat_id,)).rowcount == 1

    # --- messages -------------------------------------------------------------------
    def add_message(
        self,
        chat_id: str,
        role: str,
        text: str,
        *,
        kind: str = "text",
        sources: list[dict[str, Any]] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        message = {
            "id": _id("msg"),
            "chat_id": chat_id,
            "role": role,
            "kind": kind,
            "text": text,
            "sources_json": json.dumps(sources or []),
            "payload_json": json.dumps(payload or {}),
            "created_at": _now(),
        }
        with self._connect() as db:
            db.execute(
                "INSERT INTO messages(id, chat_id, role, kind, text, sources_json, payload_json, created_at) "
                "VALUES (:id, :chat_id, :role, :kind, :text, :sources_json, :payload_json, :created_at)",
                message,
            )
            db.execute("UPDATE chats SET updated_at=? WHERE id=?", (message["created_at"], chat_id))
        return _message(message)

    def update_message(
        self, message_id: str, *, kind: str | None = None, payload: dict[str, Any] | None = None
    ) -> None:
        with self._connect() as db:
            if kind is not None:
                db.execute("UPDATE messages SET kind=? WHERE id=?", (kind, message_id))
            if payload is not None:
                db.execute("UPDATE messages SET payload_json=? WHERE id=?", (json.dumps(payload), message_id))

    def get_message(self, message_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
        return _message(dict(row)) if row else None

    def messages(self, chat_id: str) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM messages WHERE chat_id=? ORDER BY created_at, rowid", (chat_id,)
            ).fetchall()
        return [_message(dict(row)) for row in rows]


def _message(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "chat_id": row["chat_id"],
        "role": row["role"],
        "kind": row["kind"],
        "text": row["text"],
        "sources": json.loads(row.get("sources_json") or "[]"),
        "payload": json.loads(row.get("payload_json") or "{}"),
        "created_at": row["created_at"],
    }
