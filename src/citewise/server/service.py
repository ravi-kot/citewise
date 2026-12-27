"""The assistant behind the web app and the API: chats, saved knowledge, library and jobs."""

from __future__ import annotations

import re
import shutil
import threading
from pathlib import Path
from typing import Any

from citewise import index as idx
from citewise.answer import CITATION, Answer, Assistant, source_card
from citewise.config import COLLECTION_FILE, MEDIA_SUFFIXES, Workspace
from citewise.ingest import SUPPORTED_SUFFIXES, media, transcribe
from citewise.jobs import Jobs
from citewise.llm import LLM
from citewise.server.store import ChatStore

UPDATE_PHRASE = re.compile(r"^\s*/?(?:update|save|remember)[\s_]+(?:knowledge|this)\b[:\s-]*", re.I)
KEEP_RECENT = 4  # turns kept word for word when older ones are summarized
PROMPT_OVERHEAD_TOKENS = 2900  # rules + evidence, for the context meter before the first answer
ROLES = {"primary", "transcript", "qa_transcript", "guest", "reference", "external"}


class ServiceError(ValueError):
    """A request the user can fix (bad name, wrong file type, nothing to confirm)."""


def _tokens(text: str) -> int:
    return len(text) // 4


def _title(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= 60 else text[:57].rsplit(" ", 1)[0] + "…"


class Service:
    def __init__(self, ws: Workspace, *, llm: LLM | None = None) -> None:
        self.ws = ws
        self.llm = llm or LLM(ws.settings.models)
        self.assistant = Assistant(ws, self.llm)
        self.chats = ChatStore(ws.state_dir / "chats.sqlite")
        self.jobs = Jobs(ws, self.llm)
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, chat_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(chat_id, threading.Lock())

    def info(self) -> dict[str, Any]:
        a = self.ws.settings.assistant
        return {
            "name": a.name,
            "owner": a.owner,
            "models": {
                "chat": self.llm.chat_model,
                "embedding": self.llm.embedding_model,
                "backend": self.ws.settings.models.backend,
            },
            "collections": [
                {"name": c.name, "title": c.title, "letter": c.letter, "role": c.role, "note": c.note}
                for c in self.ws.collections()
            ],
            "live_search": self.ws.settings.live_search.provider,
            "media": transcribe.available(),
        }

    # ------------------------------------------------------------------ start-up
    def start_background(self) -> None:
        """Index what changed while the server was off, transcribe dropped-in media, check watched channels."""
        for collection in self.ws.collections():
            for path in media.untranscribed(self.ws, collection):
                self.jobs.submit("file", path=str(path), collection=collection.name)
            if idx.stale(self.ws, collection):
                self.jobs.submit("index", collection=collection.name)
        self.jobs.start()
        threading.Thread(target=self._watch_loop, name="citewise-watch", daemon=True).start()

    def _watch_loop(self) -> None:
        import time

        while True:
            self.refresh_watched()
            time.sleep(max(1, self.ws.settings.jobs.watch_hours) * 3600)

    def refresh_watched(self) -> int:
        watched = media.Registry(self.ws).watched
        for item in watched:
            self.jobs.submit("url", url=item["url"], collection=item["collection"])
        return len(watched)

    # ------------------------------------------------------------------ chat turns
    def send(self, chat_id: str, text: str, mode: str = "ask", think: bool | None = None) -> list[dict[str, Any]]:
        chat = self.chats.get_chat(chat_id)
        if chat is None:
            raise KeyError(chat_id)
        text = text.strip()
        if not text:
            raise ServiceError("Type a question, or the knowledge to save.")
        with self._lock(chat_id):
            created: list[dict[str, Any]] = []
            pending = self._pending(chat_id)
            if pending is not None:  # a new message replaces an unanswered confirmation
                pending["payload"]["status"] = "cancelled"
                self.chats.update_message(pending["id"], payload=pending["payload"])
                created.append(self.chats.get_message(pending["id"]) or pending)
            is_update = mode == "update" or bool(UPDATE_PHRASE.match(text))
            body = UPDATE_PHRASE.sub("", text, count=1).strip() if UPDATE_PHRASE.match(text) else text
            if is_update and not body:
                raise ServiceError("Add the knowledge to save after “update knowledge”.")
            created.append(
                self.chats.add_message(
                    chat_id, "user", text, kind="update" if is_update else "text", payload={"think": bool(think)}
                )
            )
            if chat["title"] == "New chat":
                self.chats.update_chat(chat_id, title=_title(body))
            last_query, _ = self._last_exchange(chat_id)
            if is_update:
                proposal = self.assistant.knowledge.propose(body, self.llm, question=last_query)
                created.append(
                    self.chats.add_message(
                        chat_id,
                        "assistant",
                        "Save this to your knowledge?",
                        kind="confirm",
                        payload={"proposal": proposal, "status": "pending"},
                    )
                )
                return created
            created += self._auto_compact(chat_id, exclude=created[-1]["id"])
            history = self._history(chat_id, exclude=created[-1]["id"])
            follow_up = bool(history) and len(re.findall(r"\w{4,}", body)) <= 4
            answer = self.assistant.answer(
                body,
                history=history,
                think=bool(think),
                query=f"{last_query} {body}" if follow_up and last_query else "",
            )
            created.append(self._record(chat_id, body, answer))
            return created

    def _record(self, chat_id: str, question: str, answer: Answer, *, note: str = "") -> dict[str, Any]:
        if not answer.supported:
            return self.chats.add_message(chat_id, "assistant", answer.text, kind="text")
        trace = {**answer.trace, **({"thinking": answer.thinking} if answer.thinking else {})}
        payload = {"query": question, "trace": trace, **({"note": note} if note else {})}
        return self.chats.add_message(
            chat_id,
            "assistant",
            answer.text,
            kind="answer",
            sources=[source_card(e) for e in answer.evidence],
            payload=payload,
        )

    def confirm(self, chat_id: str, decision: str) -> list[dict[str, Any]]:
        """Resolve the chat's pending knowledge update: save, replace (the related item), or cancel."""
        if self.chats.get_chat(chat_id) is None:
            raise KeyError(chat_id)
        with self._lock(chat_id):
            pending = self._pending(chat_id)
            if pending is None:
                raise ServiceError("There is nothing waiting for confirmation in this chat.")
            payload = pending["payload"]
            if decision not in {"save", "replace"}:
                payload["status"] = "cancelled"
                self.chats.update_message(pending["id"], payload=payload)
                return [self.chats.get_message(pending["id"]) or pending]
            proposal = payload["proposal"]
            item = self.assistant.knowledge.save(
                proposal, self.llm, replace=decision == "replace", chat_id=chat_id, message_id=pending["id"]
            )
            payload.update(status="saved", item_id=item.get("id", ""), replaced=decision == "replace")
            self.chats.update_message(pending["id"], payload=payload)
            created = [self.chats.get_message(pending["id"]) or pending]
            question = proposal.get("question") or ""
            if question:  # answer the last question again, now with the saved knowledge
                think = self._last_think(chat_id)
                answer = self.assistant.answer(
                    question, history=self._history(chat_id), think=think, force_knowledge=item.get("id", "")
                )
                created.append(
                    self._record(chat_id, question, answer, note="Answered again with your saved knowledge.")
                )
            return created

    def _pending(self, chat_id: str) -> dict[str, Any] | None:
        for message in reversed(self.chats.messages(chat_id)):
            if message["kind"] == "confirm":
                return message if message["payload"].get("status") == "pending" else None
        return None

    def _last_exchange(self, chat_id: str) -> tuple[str, str]:
        for message in reversed(self.chats.messages(chat_id)):
            if message["kind"] == "answer":
                return str(message["payload"].get("query") or ""), message["text"]
        return "", ""

    def _last_think(self, chat_id: str) -> bool:
        for message in reversed(self.chats.messages(chat_id)):
            if message["role"] == "user" and "think" in message["payload"]:
                return bool(message["payload"]["think"])
        return False

    # ------------------------------------------------------------------ conversation memory
    def _recent_lines(self, chat_id: str, exclude: str = "") -> list[tuple[str, str]]:
        chat = self.chats.get_chat(chat_id) or {}
        upto = chat.get("summary_upto") or ""
        seen = not upto
        lines = []
        for message in self.chats.messages(chat_id):
            if not seen:
                seen = message["id"] == upto
                continue
            if message["id"] == exclude:
                continue
            if message["role"] == "user" and message["kind"] in {"text", "update"}:
                lines.append((message["id"], f"User: {message['text'].strip()}"))
            elif message["role"] == "assistant" and message["kind"] in {"answer", "text"}:
                answer = CITATION.sub("", message["text"]).strip()
                lines.append((message["id"], f"Assistant: {answer if len(answer) <= 1800 else answer[:1800] + ' …'}"))
        return lines

    def _history(self, chat_id: str, exclude: str = "") -> str:
        summary = ((self.chats.get_chat(chat_id) or {}).get("summary") or "").strip()
        lines = [line for _, line in self._recent_lines(chat_id, exclude)]
        return "\n".join(([f"Summary of earlier conversation: {summary}"] if summary else []) + lines)

    def _auto_compact(self, chat_id: str, exclude: str = "") -> list[dict[str, Any]]:
        if _tokens(self._history(chat_id, exclude)) <= self.ws.settings.retrieval.history_tokens:
            return []
        if not (self._compact(chat_id, exclude=exclude) or self._compact(chat_id, keep=2, exclude=exclude)):
            return []
        return [
            self.chats.add_message(
                chat_id,
                "assistant",
                "Earlier messages were summarized to keep this conversation within the model's memory.",
                kind="notice",
            )
        ]

    def compact(self, chat_id: str) -> dict[str, Any]:
        if self.chats.get_chat(chat_id) is None:
            raise KeyError(chat_id)
        with self._lock(chat_id):
            if self._compact(chat_id, keep=2):
                self.chats.add_message(
                    chat_id,
                    "assistant",
                    "Earlier messages were summarized. The assistant keeps the gist and the last exchange.",
                    kind="notice",
                )
        return self.context_status(chat_id)

    def _compact(self, chat_id: str, *, keep: int = KEEP_RECENT, exclude: str = "") -> bool:
        lines = self._recent_lines(chat_id, exclude)
        older = lines[:-keep] if keep else lines
        if not older:
            return False
        summary = ((self.chats.get_chat(chat_id) or {}).get("summary") or "").strip()
        transcript = "\n".join(line for _, line in older)
        new_summary = self.assistant.summarize(summary, transcript) or (summary + " " + transcript)[-1500:]
        self.chats.set_summary(chat_id, new_summary[:4000], older[-1][0])
        return True

    def context_status(self, chat_id: str) -> dict[str, Any]:
        chat = self.chats.get_chat(chat_id) or {}
        history = _tokens(self._history(chat_id))
        last = None
        for message in reversed(self.chats.messages(chat_id)):
            if message["kind"] == "notice" and "summarized" in message["text"]:
                break
            if message["payload"].get("trace"):
                last = message["payload"]["trace"]
                break
        used = (
            (last["prompt_tokens"] + last["output_tokens"])
            if last and last.get("prompt_tokens")
            else history + PROMPT_OVERHEAD_TOKENS
        )
        window = (last or {}).get("context_window") or self.llm.context_window()
        return {
            "used": used,
            "window": window,
            "history": history,
            "budget": self.ws.settings.retrieval.history_tokens,
            "summarized": bool(chat.get("summary")),
            "compactable": len(self._recent_lines(chat_id)) > 2,
        }

    # ------------------------------------------------------------------ saved knowledge
    def knowledge(self) -> list[dict[str, Any]]:
        items = self.assistant.knowledge.items()
        titles: dict[str, str | None] = {}
        for item in items:
            chat_id = item.get("chat_id") or ""
            if chat_id not in titles:
                titles[chat_id] = (self.chats.get_chat(chat_id) or {}).get("title") if chat_id else None
            item["chat_title"] = titles[chat_id] or ""
            if titles[chat_id] is None:
                item["chat_id"] = ""
            item["type"] = item.get("kind", "")
        return items

    def search_knowledge(self, query: str) -> dict[str, Any]:
        found = self.assistant.knowledge.find(query, self.llm)
        enriched = {item["id"]: item for item in self.knowledge()}
        found["items"] = [
            {**enriched.get(i["id"], i), **({"score": i["score"]} if "score" in i else {})} for i in found["items"]
        ]
        return found

    def remove_knowledge(self, item_id: str) -> None:
        if not self.assistant.knowledge.delete(item_id):
            raise KeyError(item_id)

    # ------------------------------------------------------------------ library
    def library(self) -> list[dict[str, Any]]:
        folders = []
        for collection in self.ws.collections():
            built = idx.meta(self.ws, collection.name).get("files") or {}
            files = []
            for path in idx.collection_files(self.ws, collection) + media.untranscribed(self.ws, collection):
                rel = path.relative_to(self.ws.data_dir).as_posix()
                files.append(
                    {
                        "path": rel,
                        "name": path.name,
                        "title": path.stem,
                        "size": path.stat().st_size,
                        "indexed": rel in built,
                        "media": path.suffix.lower() in MEDIA_SUFFIXES,
                    }
                )
            folders.append(
                {
                    "id": collection.name,
                    "name": collection.title,
                    "role": collection.role,
                    "letter": collection.letter,
                    "note": collection.note,
                    "files": files,
                }
            )
        return folders

    def create_folder(self, name: str, role: str = "") -> dict[str, Any]:
        folder_name = re.sub(r"[^\w\- ]+", "", name).strip().replace(" ", "_").lower()[:60]
        if not folder_name:
            raise ServiceError("Use letters or numbers in the folder name.")
        folder = self.ws.data_dir / folder_name
        if folder.exists():
            raise ServiceError("A folder with that name already exists.")
        folder.mkdir(parents=True)
        if role in ROLES or name.strip() != folder_name:
            lines = [f'title = "{name.strip()[:80]}"'] + ([f'role = "{role}"'] if role in ROLES else [])
            (folder / COLLECTION_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
        collection = self.ws.collection(folder_name)
        return {
            "id": collection.name,
            "name": collection.title,
            "role": collection.role,
            "letter": collection.letter,
            "files": [],
        }

    def save_upload(self, folder_id: str, filename: str, data: bytes) -> dict[str, Any]:
        collection = self._collection(folder_id)
        name = Path(filename).name
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES | MEDIA_SUFFIXES:
            raise ServiceError(f"{name}: use PDF, DOCX, HTML, Markdown, text, subtitles, or an audio/video file.")
        if suffix in MEDIA_SUFFIXES and not transcribe.available():
            raise ServiceError('Audio and video need transcription: pip install "citewise[media]" on the server.')
        target = self.ws.data_dir / collection.name / name
        target.write_bytes(data)
        if suffix in MEDIA_SUFFIXES:
            return {"saved": name, "job": self.jobs.submit("file", path=str(target), collection=collection.name)}
        return {"saved": name, "job": self.jobs.submit("index", collection=collection.name)}

    def add_link(
        self, folder_id: str, url: str, *, speakers: list[str] | None = None, watch: bool = False
    ) -> dict[str, Any]:
        collection = self._collection(folder_id)
        if not media.is_url(url):
            raise ServiceError("Paste a full link starting with http:// or https://")
        if watch:
            media.Registry(self.ws).watch(url, collection.name)
        return self.jobs.submit(
            "url", url=url.strip(), collection=collection.name, speakers=[s for s in speakers or [] if s.strip()]
        )

    def remove_file(self, rel: str) -> dict[str, Any]:
        """Move a file to .citewise/trash/ (not erased) and rebuild its collection."""
        path = self.library_file(rel)
        collection = path.relative_to(self.ws.data_dir).parts[0]
        trash = self.ws.state_dir / "trash" / path.relative_to(self.ws.data_dir)
        trash.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(trash))
        return {"removed": path.name, "job": self.jobs.submit("index", collection=collection)}

    def library_file(self, rel: str) -> Path:
        path = (self.ws.data_dir / rel).resolve()
        if self.ws.data_dir.resolve() not in path.parents or not path.is_file():
            raise ServiceError("That file is not in the library.")
        return path

    def rebuild(self, target: str) -> dict[str, Any]:
        names = [c.name for c in self.ws.collections()] if target in {"", "all"} else [self._collection(target).name]
        for name in names:
            self.jobs.submit("index", collection=name)
        return self.jobs.status()

    def _collection(self, name: str):
        try:
            return self.ws.collection(name)
        except KeyError as exc:
            raise ServiceError(f"No library folder named {name}.") from exc
