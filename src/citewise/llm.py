"""Model backends: Ollama (default) and any OpenAI-compatible server (vLLM, SGLang, llama.cpp, LM Studio).

Only the standard library is used for HTTP, so the base install stays small.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from typing import Any
from urllib import error, request

import numpy as np

from citewise.config import ModelsConfig


class ModelError(RuntimeError):
    """The model server is unreachable or returned something unusable."""


@dataclass
class Generation:
    text: str
    thinking: str = ""
    model: str = ""
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    context_window: int = 0
    truncated: bool = False  # stopped at max_tokens

    def trace(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if k not in {"text", "thinking"} and (k != "truncated" or v)}


_THINK = re.compile(r"<think>.*?</think>", re.S)


def _split_thinking(text: str, thinking: str = "") -> tuple[str, str]:
    """Some servers inline the reasoning as <think>...</think>; keep it apart from the answer."""
    inline = re.findall(r"<think>(.*?)</think>", text, flags=re.S)
    if "</think>" in text and "<think>" not in text:  # template opened the tag in the prompt
        head, _, text = text.partition("</think>")
        inline.append(head)
    return _THINK.sub("", text).strip(), (thinking or "\n".join(inline)).strip()


class _HTTP:
    def __init__(self, base_url: str, timeout: int, headers: dict[str, str] | None = None) -> None:
        if not base_url.startswith(("http://", "https://")):
            base_url = "http://" + base_url
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json", **(headers or {})}

    def get(self, path: str, timeout: int | None = None) -> dict[str, Any]:
        req = request.Request(self.base_url + path, headers=self.headers)
        return self._open(req, path, timeout)

    def post(self, path: str, body: dict[str, Any], timeout: int | None = None) -> dict[str, Any]:
        req = request.Request(self.base_url + path, data=json.dumps(body).encode(), headers=self.headers, method="POST")
        return self._open(req, path, timeout)

    def stream(self, path: str, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
        req = request.Request(self.base_url + path, data=json.dumps(body).encode(), headers=self.headers, method="POST")
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                for line in response:
                    if line.strip():
                        yield json.loads(line)
        except (OSError, error.URLError, ValueError) as exc:
            raise ModelError(f"{self.base_url}{path}: {exc}") from exc

    def _open(self, req: request.Request, path: str, timeout: int | None) -> dict[str, Any]:
        try:
            with request.urlopen(req, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8") or "{}")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise ModelError(f"{self.base_url}{path} returned HTTP {exc.code}: {detail}") from exc
        except (OSError, error.URLError, ValueError) as exc:
            raise ModelError(f"Cannot reach the model server at {self.base_url} ({exc}).") from exc


class OllamaBackend:
    name = "ollama"

    def __init__(self, base_url: str, *, timeout: int = 300, keep_alive: str = "30m") -> None:
        self.http = _HTTP(base_url, timeout)
        self.keep_alive = keep_alive

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        think: bool | None,
        temperature: float,
        context: int,
        max_tokens: int = 0,
    ) -> Generation:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": context,
            "presence_penalty": 1.5 if think else 0.0,
        }
        if max_tokens:
            options["num_predict"] = max_tokens
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,  # no cold load after a few idle minutes
            "options": options,  # num_ctx fixed per model: a change would make Ollama reload it
        }
        if think is not None:
            body["think"] = think
        payload = self.http.post("/api/chat", body)
        message = payload.get("message") or {}
        text, thinking = _split_thinking(str(message.get("content") or ""), str(message.get("thinking") or ""))
        return Generation(
            text=text,
            thinking=thinking,
            model=model,
            prompt_tokens=int(payload.get("prompt_eval_count") or 0),
            output_tokens=int(payload.get("eval_count") or 0),
            seconds=round(float(payload.get("total_duration") or 0) / 1e9, 1),
            context_window=context,
            truncated=payload.get("done_reason") == "length",
        )

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        payload = self.http.post("/api/embed", {"model": model, "input": texts, "keep_alive": self.keep_alive})
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ModelError(f"Ollama returned no embeddings for {model}.")
        return vectors

    def models(self) -> list[str]:
        return sorted(m.get("name", "") for m in self.http.get("/api/tags", timeout=5).get("models", []))

    def loaded(self) -> list[dict[str, Any]]:
        """Models in memory now, with their VRAM use (bytes)."""
        return list(self.http.get("/api/ps", timeout=5).get("models", []))

    def unload(self, model: str) -> None:
        self.http.post("/api/generate", {"model": model, "keep_alive": 0}, timeout=30)

    def pull(self, model: str, progress: Callable[[str], None] | None = None) -> None:
        last = ""
        for event in self.http.stream("/api/pull", {"model": model, "stream": True}):
            if "error" in event:
                raise ModelError(f"Could not download {model}: {event['error']}")
            status = event.get("status", "")
            if event.get("total"):
                status = f"{status} {int(100 * event.get('completed', 0) / event['total'])}%"
            if progress and status != last:
                progress(status)
                last = status


class OpenAIBackend:
    """vLLM, SGLang, llama.cpp server, LM Studio, or any /v1 server."""

    name = "openai"

    def __init__(self, base_url: str, *, timeout: int = 300, api_key: str = "") -> None:
        base_url = base_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        self.http = _HTTP(base_url, timeout, {"Authorization": f"Bearer {api_key}"} if api_key else None)

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        think: bool | None,
        temperature: float,
        context: int,
        max_tokens: int = 0,
    ) -> Generation:
        body: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature}
        if max_tokens:
            body["max_tokens"] = max_tokens
        if think:
            body["presence_penalty"] = 1.5
        if think is not None:  # Qwen chat templates on vLLM and SGLang read this switch
            body["chat_template_kwargs"] = {"enable_thinking": think}
        started = time.monotonic()
        payload = self.http.post("/chat/completions", body)
        try:
            choice = payload["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError) as exc:
            raise ModelError(f"Unexpected reply from {self.http.base_url}: {str(payload)[:200]}") from exc
        reasoning = str(message.get("reasoning_content") or message.get("reasoning") or "")
        text, thinking = _split_thinking(str(message.get("content") or ""), reasoning)
        usage = payload.get("usage") or {}
        return Generation(
            text=text,
            thinking=thinking,
            model=model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            seconds=round(time.monotonic() - started, 1),
            context_window=context,
            truncated=choice.get("finish_reason") == "length",
        )

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        payload = self.http.post("/embeddings", {"model": model, "input": texts})
        rows = sorted(payload.get("data") or [], key=lambda row: row.get("index", 0))
        if len(rows) != len(texts):
            raise ModelError(f"{self.http.base_url} returned no embeddings for {model}.")
        return [row["embedding"] for row in rows]

    def models(self) -> list[str]:
        return sorted(m.get("id", "") for m in self.http.get("/models", timeout=5).get("data", []))

    def loaded(self) -> list[dict[str, Any]]:
        return []

    def unload(self, model: str) -> None:  # OpenAI-compatible servers keep their model loaded
        return None

    def pull(self, model: str, progress: Callable[[str], None] | None = None) -> None:
        raise ModelError("This server loads its model at start-up; there is nothing to download from here.")


def make_backend(kind: str, base_url: str, cfg: ModelsConfig) -> OllamaBackend | OpenAIBackend:
    if kind == "openai":
        return OpenAIBackend(
            base_url, timeout=cfg.timeout, api_key=os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else ""
        )
    return OllamaBackend(base_url, timeout=cfg.timeout, keep_alive=cfg.keep_alive)


class LLM:
    """The chat and embedding models a workspace is configured with."""

    def __init__(self, cfg: ModelsConfig) -> None:
        self.cfg = cfg
        self.chat_backend = make_backend(cfg.backend, cfg.base_url, cfg)
        embed_kind = cfg.embedding_backend or cfg.backend
        embed_url = cfg.embedding_base_url or cfg.base_url
        same = embed_kind == cfg.backend and embed_url == cfg.base_url
        self.embed_backend = self.chat_backend if same else make_backend(embed_kind, embed_url, cfg)

    @property
    def chat_model(self) -> str:
        return self.cfg.chat

    @property
    def embedding_model(self) -> str:
        return self.cfg.embedding

    def context_window(self, think: bool = False) -> int:
        return self.cfg.think_context if think else self.cfg.context

    def generate(
        self, prompt: str, *, system: str = "", think: bool = False, temperature: float | None = None
    ) -> Generation:
        """One answer. ``think`` uses the thinking model if one is set, else asks the chat model to reason.

        Reasoning has a budget (``[models] think_tokens``). Small models can reason in circles; when the
        budget runs out before an answer, the notes so far are handed to a direct (non-thinking) call."""
        model = (self.cfg.thinking or self.cfg.chat) if think else self.cfg.chat
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        temp = temperature if temperature is not None else (0.6 if think else 0.1)
        if not think:
            return self.chat_backend.chat(model, messages, think=False, temperature=temp, context=self.context_window())
        result = self.chat_backend.chat(
            model,
            messages,
            think=True,
            temperature=temp,
            context=self.context_window(True),
            max_tokens=self.cfg.think_tokens,
        )
        if result.text or not result.truncated:
            return result
        notes = result.thinking[-4000:]
        follow = messages[:-1] + [
            {
                "role": "user",
                "content": f"{prompt}\n\nYour notes so far (unfinished; check them):\n{notes}\n\nNow write the final answer.",
            }
        ]
        answer = self.chat_backend.chat(
            self.cfg.chat, follow, think=False, temperature=0.1, context=self.context_window(True)
        )
        answer.thinking = (
            result.thinking + "\n\n[Reasoning stopped at the thinking budget; the answer was written from these notes.]"
        )
        answer.output_tokens += result.output_tokens
        answer.seconds = round(answer.seconds + result.seconds, 1)
        answer.truncated = True
        return answer

    def embed(self, texts: list[str], *, batch_size: int = 16) -> np.ndarray:
        """Unit-length float32 vectors, one row per text."""
        rows: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            rows += self.embed_backend.embed(self.cfg.embedding, texts[start : start + batch_size])
        matrix = np.asarray(rows, dtype=np.float32).reshape(len(texts), -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-9)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
