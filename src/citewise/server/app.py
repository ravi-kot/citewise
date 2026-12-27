"""HTTP: the web app (/), its REST API (/api) and an OpenAI-compatible endpoint (/v1).

The OpenAI-compatible endpoint lets any chat client or agent use the assistant:

    POST /v1/chat/completions   {"model": "citewise", "messages": [...], "think": false}

The answer is in ``choices[0].message.content`` (with [S1]-style citations) and the sources in
``citations``. Streaming clients get the whole answer as one chunk.
"""

from __future__ import annotations

import hmac
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from citewise import __version__
from citewise.answer import source_card
from citewise.server.service import Service, ServiceError

STATIC = Path(__file__).resolve().parent / "static"


class NewChat(BaseModel):
    project_id: str | None = None


class ChatPatch(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    project_id: str | None = None
    move: bool = False


class NewProject(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class Turn(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    mode: str = "ask"
    think: bool = False


class Decision(BaseModel):
    decision: str


class FilePath(BaseModel):
    path: str = Field(min_length=1, max_length=1000)


class KnowledgeSearch(BaseModel):
    query: str = Field(default="", max_length=500)


class NewFolder(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    role: str = ""


class Link(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    speakers: list[str] = Field(default_factory=list)
    watch: bool = False


class ChatMessage(BaseModel):
    role: str
    content: Any = ""


class Completion(BaseModel):
    model: str = "citewise"
    messages: list[ChatMessage]
    stream: bool = False
    think: bool = False


def create_app(service: Service, *, tokens: frozenset[str] = frozenset()) -> FastAPI:
    app = FastAPI(title=service.ws.settings.assistant.name, version=__version__, docs_url=None, redoc_url=None)

    def authorized(authorization: str = Header(default="")) -> None:
        if not tokens:
            return
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not any(hmac.compare_digest(token.strip(), t) for t in tokens):
            raise HTTPException(status_code=401, detail="Access token missing or invalid.")

    guarded = [Depends(authorized)]

    def fail(exc: Exception) -> HTTPException:
        return (
            HTTPException(status_code=404, detail="Not found.")
            if isinstance(exc, KeyError)
            else HTTPException(status_code=400, detail=str(exc))
        )

    # --- page ---------------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/static/{name}")
    def static(name: str) -> FileResponse:
        if name not in {"app.js", "app.css"}:
            raise HTTPException(status_code=404)
        return FileResponse(
            STATIC / name,
            media_type="text/javascript" if name.endswith(".js") else "text/css",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {**service.info(), "auth": bool(tokens)}

    # --- projects and chats -------------------------------------------------------------
    @app.get("/api/sidebar", dependencies=guarded)
    def sidebar() -> dict[str, Any]:
        return {"projects": service.chats.list_projects(), "chats": service.chats.list_chats()}

    @app.post("/api/projects", dependencies=guarded)
    def new_project(body: NewProject) -> dict[str, Any]:
        return service.chats.create_project(body.name)

    @app.patch("/api/projects/{project_id}", dependencies=guarded)
    def rename_project(project_id: str, body: NewProject) -> dict[str, bool]:
        if not service.chats.rename_project(project_id, body.name):
            raise HTTPException(status_code=404, detail="Project not found.")
        return {"ok": True}

    @app.delete("/api/projects/{project_id}", dependencies=guarded)
    def delete_project(project_id: str) -> dict[str, bool]:
        if not service.chats.delete_project(project_id):
            raise HTTPException(status_code=404, detail="Project not found.")
        return {"ok": True}

    @app.post("/api/chats", dependencies=guarded)
    def new_chat(body: NewChat) -> dict[str, Any]:
        return service.chats.create_chat(body.project_id)

    @app.get("/api/chats/{chat_id}", dependencies=guarded)
    def get_chat(chat_id: str) -> dict[str, Any]:
        chat = service.chats.get_chat(chat_id)
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found.")
        return {"chat": chat, "messages": service.chats.messages(chat_id), "context": service.context_status(chat_id)}

    @app.patch("/api/chats/{chat_id}", dependencies=guarded)
    def patch_chat(chat_id: str, body: ChatPatch) -> dict[str, bool]:
        if not service.chats.update_chat(chat_id, title=body.title, project_id=body.project_id if body.move else False):
            raise HTTPException(status_code=404, detail="Chat not found.")
        return {"ok": True}

    @app.delete("/api/chats/{chat_id}", dependencies=guarded)
    def delete_chat(chat_id: str) -> dict[str, bool]:
        if not service.chats.delete_chat(chat_id):
            raise HTTPException(status_code=404, detail="Chat not found.")
        return {"ok": True}

    @app.post("/api/chats/{chat_id}/messages", dependencies=guarded)
    def send(chat_id: str, body: Turn) -> dict[str, Any]:
        try:
            return {
                "messages": service.send(chat_id, body.text, body.mode, think=body.think),
                "chat": service.chats.get_chat(chat_id),
            }
        except (ServiceError, KeyError) as exc:
            raise fail(exc) from exc

    @app.post("/api/chats/{chat_id}/confirm", dependencies=guarded)
    def confirm(chat_id: str, body: Decision) -> dict[str, Any]:
        try:
            return {"messages": service.confirm(chat_id, body.decision)}
        except (ServiceError, KeyError) as exc:
            raise fail(exc) from exc

    @app.post("/api/chats/{chat_id}/compact", dependencies=guarded)
    def compact(chat_id: str) -> dict[str, Any]:
        try:
            return {"context": service.compact(chat_id)}
        except (ServiceError, KeyError) as exc:
            raise fail(exc) from exc

    # --- sources under answers ------------------------------------------------------------
    def stored_source(message_id: str, index: int) -> dict[str, Any]:
        message = service.chats.get_message(message_id)
        if message is None or not 0 <= index < len(message["sources"]):
            raise HTTPException(status_code=404, detail="Source not found.")
        return message["sources"][index]

    @app.get("/api/messages/{message_id}/sources/{index}/page", dependencies=guarded)
    def source_page(message_id: str, index: int) -> Response:
        source = stored_source(message_id, index)
        try:
            path = service.library_file(source.get("path") or "")
        except ServiceError as exc:
            raise fail(exc) from exc
        rendered = render_page(path, int(source.get("page") or 0), str(source.get("quote") or ""))
        if rendered is None:
            raise HTTPException(status_code=404, detail="No page preview for this source.")
        png, top = rendered
        return Response(png, media_type="image/png", headers={"X-Highlight-Top": str(top)})

    @app.get("/api/messages/{message_id}/sources/{index}/file", dependencies=guarded)
    def source_file(message_id: str, index: int) -> FileResponse:
        try:
            return _inline(service.library_file(stored_source(message_id, index).get("path") or ""))
        except ServiceError as exc:
            raise fail(exc) from exc

    # --- saved knowledge ------------------------------------------------------------------
    @app.get("/api/knowledge", dependencies=guarded)
    def knowledge() -> dict[str, Any]:
        return {"items": service.knowledge()}

    @app.post("/api/knowledge/search", dependencies=guarded)
    def search_knowledge(body: KnowledgeSearch) -> dict[str, Any]:
        return service.search_knowledge(body.query)

    @app.post("/api/knowledge/{item_id}/delete", dependencies=guarded)
    def remove_knowledge(item_id: str) -> dict[str, bool]:
        try:
            service.remove_knowledge(item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Saved knowledge not found.") from exc
        return {"ok": True}

    # --- library and jobs -----------------------------------------------------------------
    @app.get("/api/library", dependencies=guarded)
    def library() -> dict[str, Any]:
        return {"folders": service.library(), "jobs": service.jobs.status()}

    @app.post("/api/library/folders", dependencies=guarded)
    def new_folder(body: NewFolder) -> dict[str, Any]:
        try:
            return service.create_folder(body.name, body.role)
        except (ServiceError, OSError) as exc:
            raise fail(exc) from exc

    @app.post("/api/library/folders/{folder_id}/files", dependencies=guarded)
    async def upload(folder_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
        saved = []
        try:
            for item in files:
                saved.append(service.save_upload(folder_id, item.filename or "document", await item.read()))
        except ServiceError as exc:
            raise fail(exc) from exc
        return {"saved": saved, "jobs": service.jobs.status()}

    @app.post("/api/library/folders/{folder_id}/links", dependencies=guarded)
    def add_link(folder_id: str, body: Link) -> dict[str, Any]:
        try:
            return {
                "job": service.add_link(folder_id, body.url, speakers=body.speakers, watch=body.watch),
                "jobs": service.jobs.status(),
            }
        except ServiceError as exc:
            raise fail(exc) from exc

    @app.post("/api/library/file/delete", dependencies=guarded)
    def remove_file(body: FilePath) -> dict[str, Any]:
        try:
            return {**service.remove_file(body.path), "jobs": service.jobs.status()}
        except (ServiceError, OSError) as exc:
            raise fail(exc) from exc

    @app.get("/api/library/file", dependencies=guarded)
    def library_file(path: str) -> FileResponse:
        try:
            return _inline(service.library_file(path))
        except ServiceError as exc:
            raise fail(exc) from exc

    @app.post("/api/library/rebuild", dependencies=guarded)
    def rebuild(target: str = "all") -> dict[str, Any]:
        try:
            return service.rebuild(target)
        except ServiceError as exc:
            raise fail(exc) from exc

    @app.get("/api/jobs", dependencies=guarded)
    def jobs() -> dict[str, Any]:
        return service.jobs.status()

    # --- OpenAI-compatible ----------------------------------------------------------------
    @app.get("/v1/models", dependencies=guarded)
    def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "citewise", "object": "model", "owned_by": "citewise", "created": 0}]}

    @app.post("/v1/chat/completions", dependencies=guarded)
    def completions(body: Completion) -> Any:
        turns = [(m.role, _content(m.content)) for m in body.messages if m.role in {"user", "assistant"}]
        if not turns or turns[-1][0] != "user":
            raise HTTPException(status_code=400, detail="The last message must be from the user.")
        question = turns[-1][1]
        history = "\n".join(f"{'User' if r == 'user' else 'Assistant'}: {t}" for r, t in turns[:-1])[-6000:]
        answer = service.assistant.answer(question, history=history, think=body.think)
        cited = answer.cited or (answer.evidence if answer.supported else [])
        created = int(time.time())
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        citations = [source_card(e) for e in cited]
        usage = {
            "prompt_tokens": answer.trace.get("prompt_tokens", 0),
            "completion_tokens": answer.trace.get("output_tokens", 0),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        if body.stream:

            def events():
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant", "content": answer.text}, "finish_reason": None}
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                done = {
                    **chunk,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "citations": citations,
                }
                yield f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": body.model,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": answer.text}, "finish_reason": "stop"}
            ],
            "usage": usage,
            "citations": citations,
        }

    return app


def _content(value: Any) -> str:
    if isinstance(value, list):  # [{"type": "text", "text": "..."}]
        return " ".join(str(part.get("text", "")) for part in value if isinstance(part, dict))
    return str(value or "")


def _inline(path: Path) -> FileResponse:
    media = {".pdf": "application/pdf", ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8"}.get(
        path.suffix.lower()
    )
    if media is None:
        media = "application/octet-stream" if path.suffix.lower() == ".docx" else "text/plain; charset=utf-8"
    return FileResponse(path, media_type=media, headers={"Content-Disposition": "inline"})


def render_page(source: Path, page: int, quote: str = "") -> tuple[bytes, float] | None:
    """One PDF page as PNG, with the cited passage highlighted. Returns (png, highlight top 0..1)."""
    if source.suffix.lower() != ".pdf" or page < 1:
        return None
    import pymupdf

    words = re.findall(r"\S+", quote)
    windows = [" ".join(words[i : i + 6]) for i in range(0, max(len(words) - 5, 1), 6)] if words else []
    with pymupdf.open(str(source)) as document:
        if page > document.page_count:
            return None
        target = document[page - 1]
        rects = [rect for window in windows for rect in target.search_for(window)]
        top = 0.0
        if rects:
            target.add_highlight_annot(rects)
            top = min(rect.y0 for rect in rects) / target.rect.height
        return target.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False, annots=True).tobytes("png"), round(
            top, 4
        )
