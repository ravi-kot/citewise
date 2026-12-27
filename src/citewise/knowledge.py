"""Saved knowledge [K]: corrections and guidance the user confirms in chat.

Nothing is saved without confirmation. A new item is compared with what is already saved: if it
contradicts an item, the user chooses to replace it (the old one is kept as superseded, for the
record) or keep both. Saved knowledge is current guidance and is always shown to the model first.
"""

from __future__ import annotations

import calendar
import json
import re
import sqlite3
import threading
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from citewise.index import terms
from citewise.ingest import Unit
from citewise.llm import LLM

KINDS = ("recommendation", "fact", "correction", "preference", "limitation")
REPLACE_MARKERS = re.compile(
    r"\b(instead of|no longer|replace[sd]?|supersede[sd]?|is wrong|is incorrect|isn't true|is not true|actually|not anymore|outdated|correction)\b",
    re.I,
)
CONTEXT_MARKERS = re.compile(r"\b(for|when|during|before|after|if|unless|only)\b\s+\w+", re.I)
MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name} | {
    name.lower(): i for i, name in enumerate(calendar.month_abbr) if name
}
_MONTH_NAMES = "|".join(sorted(MONTHS, key=len, reverse=True))
# "in June", "during sept 2025", "March 2026" (a bare "may" is not a month)
MONTH_PHRASE = re.compile(
    rf"\b(?:(?:in|during|from|since|of)\s+({_MONTH_NAMES})\b\.?(?:\s+(\d{{4}}))?|({_MONTH_NAMES})\.?\s+(\d{{4}})\b)",
    re.I,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def extract_json(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object")
    value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("not an object")
    return value


class Knowledge:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute(
                """CREATE TABLE IF NOT EXISTS items (
                    id TEXT PRIMARY KEY, text TEXT NOT NULL, kind TEXT, applies_to TEXT, topics TEXT,
                    status TEXT NOT NULL, relation TEXT, related_id TEXT, created_at TEXT NOT NULL,
                    changed_at TEXT, chat_id TEXT, message_id TEXT, question TEXT, model TEXT, vector BLOB)"""
            )

    # ------------------------------------------------------------------ propose / save / delete
    def propose(self, text: str, llm: LLM, *, question: str = "") -> dict[str, Any]:
        """What would be saved, and how it relates to what is already saved. Saves nothing."""
        text = text.strip()
        fields = self._read(text, llm)
        related, score = self._nearest(text, llm)
        relation, reason = "new", ""
        if related is not None and score >= 0.6:
            if REPLACE_MARKERS.search(text):
                relation, reason = "contradicts", "The new text says it replaces or corrects earlier guidance."
            elif fields["applies_to"] or CONTEXT_MARKERS.search(text):
                relation, reason = "narrows", "The new text adds guidance for a specific situation."
            else:
                relation, reason = "related", "Something similar is already saved."
        return {
            "text": text,
            **fields,
            "question": question,
            "relation": relation,
            "reason": reason,
            "related": {"id": related["id"], "text": related["text"], "created_at": related["created_at"]}
            if related
            else None,
        }

    def save(
        self, proposal: dict[str, Any], llm: LLM, *, replace: bool = False, chat_id: str = "", message_id: str = ""
    ) -> dict[str, Any]:
        item_id = uuid.uuid4().hex[:12]
        vector = llm.embed_one(proposal["text"]).astype(np.float32)
        related = (proposal.get("related") or {}).get("id")
        with self.lock, self.db:
            if replace and related:
                self.db.execute(
                    "UPDATE items SET status = 'superseded', changed_at = ? WHERE id = ? AND status = 'active'",
                    (_now(), related),
                )
            self.db.execute(
                "INSERT INTO items VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    item_id,
                    proposal["text"],
                    proposal.get("kind", "fact"),
                    proposal.get("applies_to", ""),
                    json.dumps(proposal.get("topics", [])),
                    "replaces" if replace and related else proposal.get("relation", "new"),
                    related or "",
                    _now(),
                    _now(),
                    chat_id,
                    message_id,
                    proposal.get("question", ""),
                    llm.embedding_model,
                    vector.tobytes(),
                ),
            )
        return self.get(item_id) or {}

    def delete(self, item_id: str) -> bool:
        with self.lock, self.db:
            return (
                self.db.execute(
                    "UPDATE items SET status = 'deleted', changed_at = ? WHERE id = ? AND status = 'active'",
                    (_now(), item_id),
                ).rowcount
                > 0
            )

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.db.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        return self._row(row) if row else None

    def items(self, *, include_inactive: bool = False) -> list[dict[str, Any]]:
        query = (
            "SELECT * FROM items"
            + ("" if include_inactive else " WHERE status = 'active'")
            + " ORDER BY created_at DESC"
        )
        with self.lock:
            return [self._row(row) for row in self.db.execute(query).fetchall()]

    # ------------------------------------------------------------------ retrieval
    def search(
        self, question: str, vector: np.ndarray, model: str, *, limit: int = 3, force: str = ""
    ) -> list[tuple[Unit, float]]:
        """Saved items relevant to the question (cosine, or most of its words), best first."""
        with self.lock:
            rows = self.db.execute("SELECT * FROM items WHERE status = 'active' AND model = ?", (model,)).fetchall()
        wanted = set(terms(question))
        found = []
        for row in rows:
            cosine = float(np.frombuffer(row["vector"], dtype=np.float32) @ vector)
            overlap = len(wanted & set(terms(row["text"]))) / len(wanted) if wanted else 0.0
            if cosine >= 0.45 or overlap >= 0.5 or row["id"] == force:
                found.append((max(cosine, min(0.9, overlap)), row))
        found.sort(key=lambda pair: (pair[1]["id"] != force, -pair[0]))
        return [(self._unit(row), score) for score, row in found[:limit]]

    @staticmethod
    def _unit(row: sqlite3.Row) -> Unit:
        applies = f" (applies to: {row['applies_to']})" if row["applies_to"] else ""
        return Unit(
            id=row["id"],
            collection="knowledge",
            source="",
            title="Saved knowledge",
            text=f"{row['text']}{applies}",
            section=row["kind"] or "",
            published=(row["created_at"] or "")[:10],
        )

    def _nearest(self, text: str, llm: LLM) -> tuple[dict[str, Any] | None, float]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM items WHERE status = 'active' AND model = ?", (llm.embedding_model,)
            ).fetchall()
        if not rows:
            return None, 0.0
        try:
            vector = llm.embed_one(text)
        except Exception:  # noqa: BLE001 - the comparison is advisory
            return None, 0.0
        scored = [(float(np.frombuffer(row["vector"], dtype=np.float32) @ vector), row) for row in rows]
        score, row = max(scored, key=lambda pair: pair[0])
        return self._row(row), score

    @staticmethod
    def _read(text: str, llm: LLM) -> dict[str, Any]:
        """Kind, situation and topics, read by the model; simple rules if the model is unavailable."""
        prompt = (
            "Describe this note someone is saving to their knowledge base. Return JSON only: "
            f'{{"kind": one of {list(KINDS)}, "applies_to": "the situation or group it is limited to, or empty", '
            '"topics": ["2 to 4 short lowercase topic words"]}\n\n'
            f"Note: {text}"
        )
        try:
            data = extract_json(llm.generate(prompt, temperature=0).text)
            kind = str(data.get("kind", "")).lower()
            topics = [str(t).strip().lower()[:30] for t in data.get("topics", []) if str(t).strip()][:4]
            return {
                "kind": kind if kind in KINDS else "fact",
                "applies_to": str(data.get("applies_to") or "").strip()[:80],
                "topics": topics,
            }
        except Exception:  # noqa: BLE001
            lowered = text.lower()
            kind = "recommendation" if re.search(r"\b(should|recommend|use|avoid|aim)\b", lowered) else "fact"
            context = CONTEXT_MARKERS.search(text)
            return {
                "kind": kind,
                "applies_to": context.group(0) if context else "",
                "topics": list(dict.fromkeys(terms(text)))[:3],
            }

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        item = {key: row[key] for key in row.keys() if key != "vector"}
        item["topics"] = json.loads(item.get("topics") or "[]")
        item["tags"] = sorted(
            {*item["topics"], item.get("kind") or "", *([item["applies_to"].lower()] if item.get("applies_to") else [])}
            - {""}
        )
        return item

    # ------------------------------------------------------------------ "what did I save in June about sleep?"
    def find(self, query: str, llm: LLM) -> dict[str, Any]:
        """Items matching a plain-language search: the model reads dates and topic, embeddings rank."""
        items = self.items()
        query = query.strip()
        if not query:
            return {"items": items, "start": None, "end": None, "topic": ""}
        start, end, topic = read_period(query, llm)
        pool = [
            i
            for i in items
            if (not start or i["created_at"][:10] >= start) and (not end or i["created_at"][:10] <= end)
        ]
        if topic and pool:
            try:
                vectors = llm.embed([topic] + [f"{i['text']} ({', '.join(i['tags'])})" for i in pool])
                semantic = (vectors[1:] @ vectors[0]).tolist()
            except Exception:  # noqa: BLE001
                semantic = [0.0] * len(pool)
            words = set(terms(topic))
            for item, score in zip(pool, semantic, strict=True):
                item["score"] = round(
                    score + 0.08 * len(words & set(terms(item["text"] + " " + " ".join(item["tags"])))), 3
                )
            pool.sort(key=lambda i: -i["score"])
            cutoff = max(0.35, pool[0]["score"] - 0.15)
            pool = [i for i in pool if i["score"] >= cutoff][:10]
        return {"items": pool, "start": start, "end": end, "topic": topic}


def read_period(query: str, llm: LLM, today: date | None = None) -> tuple[str | None, str | None, str]:
    """(start, end, topic) from text like 'what did I save in June about sleep'."""
    today = today or date.today()
    start = end = None
    topic = query
    prompt = (
        f"Today is {today.isoformat()}. Someone is searching notes they saved. Return JSON only: "
        '{"start": "YYYY-MM-DD" or null, "end": "YYYY-MM-DD" or null, "topic": "the subject words, without dates or filler"}. '
        f"A month without a year means its most recent occurrence that is not in the future.\n\nSearch: {query}"
    )
    try:
        data = extract_json(llm.generate(prompt, temperature=0).text)
        start, end = _day(data.get("start")), _day(data.get("end"))
        topic = str(data.get("topic") or "").strip()
    except Exception:  # noqa: BLE001
        pass
    month = _month_range(query, today)  # "in September" means the whole month, whatever the model said
    if month:
        start, end = month
        if topic == query:
            topic = re.sub(r"\s+", " ", MONTH_PHRASE.sub(" ", query)).strip()
    return start, end, topic


def _day(value: Any) -> str | None:
    try:
        return date.fromisoformat(str(value)[:10]).isoformat() if value else None
    except ValueError:
        return None


def _month_range(query: str, today: date) -> tuple[str, str] | None:
    match = MONTH_PHRASE.search(query)
    if not match:
        return None
    month = MONTHS[(match.group(1) or match.group(3)).lower()]
    given = match.group(2) or match.group(4)
    year = int(given) if given else (today.year if month <= today.month else today.year - 1)
    last = calendar.monthrange(year, month)[1]
    return date(year, month, 1).isoformat(), date(year, month, last).isoformat()
