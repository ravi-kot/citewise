"""Background jobs, run one at a time: rebuilding a collection's index, and ingesting links and media.

Transcription shares the GPU with the chat model. Before each transcription the queue checks free GPU
memory (``[jobs] policy``):

* ``auto``: run now. If the GPU is short of memory, the model server unloads its models first
  (Ollama ``keep_alive: 0``); they load again on the next question. If still short, run on the CPU.
* ``nightly HH:MM``: wait until that time (a quiet window of four hours), then run.
* ``never``: refuse transcription; captions-only links (YouTube) still work.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from citewise import hardware
from citewise import index as idx
from citewise.config import Workspace
from citewise.ingest import media, transcribe
from citewise.llm import LLM


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def transcription_device(ws: Workspace) -> str:
    if ws.settings.jobs.device:
        return ws.settings.jobs.device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class Jobs:
    def __init__(
        self, ws: Workspace, llm: LLM, *, on_change: Callable[[], None] | None = None, persist: bool = True
    ) -> None:
        self.ws, self.llm = ws, llm
        self.on_change = on_change or (lambda: None)
        self.persist = persist  # False for one-off CLI runs: the server's queue file is left alone
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.queue: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []
        self.current: dict[str, Any] | None = None
        self._thread: threading.Thread | None = None
        if persist:
            self._load()

    # ------------------------------------------------------------------ queue
    def submit(self, kind: str, **params: Any) -> dict[str, Any]:
        """Queue a job and make sure the worker thread runs it."""
        job = self.enqueue(kind, **params)
        self.wake.set()
        self.start()
        return job

    def enqueue(self, kind: str, **params: Any) -> dict[str, Any]:
        """kind: "index" (collection), "url" (url, collection, speakers), "file" (path, collection, speakers)."""
        with self.lock:
            if kind == "index":  # one pending rebuild per collection is enough
                for job in self.queue:
                    if job["kind"] == "index" and job["params"].get("collection") == params.get("collection"):
                        return job
            job = {
                "id": uuid.uuid4().hex[:10],
                "kind": kind,
                "params": params,
                "state": "queued",
                "message": "",
                "created_at": _now(),
            }
            self.queue.append(job)
            self._save()
        return job

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="citewise-jobs", daemon=True)
            self._thread.start()

    def status(self) -> dict[str, Any]:
        with self.lock:
            running = self.current is not None or bool(self.queue)
            last = self.history[-1] if self.history else None
            state = (
                "running"
                if running
                else ("failed" if last and last["state"] == "failed" else "done" if last else "idle")
            )
            return {
                "state": state,
                "current": dict(self.current) if self.current else None,
                "queue": [dict(j) for j in self.queue],
                "recent": [dict(j) for j in self.history[-10:]][::-1],
                "error": last.get("message", "") if last and last["state"] == "failed" else "",
            }

    def run_pending(self) -> list[dict[str, Any]]:
        """Run everything queued, in this thread (the CLI). Returns the finished jobs."""
        finished = []
        while True:
            with self.lock:
                if not self.queue:
                    return finished
                job = self.queue.pop(0)
                self.current = job
            self._run(job)
            finished.append(job)

    def _loop(self) -> None:
        while True:
            with self.lock:
                job = self.queue.pop(0) if self.queue else None
                self.current = job
            if job is None:
                self.wake.wait(timeout=60)
                self.wake.clear()
                continue
            self._run(job)

    def _run(self, job: dict[str, Any]) -> None:
        job.update(state="running", started_at=_now())
        self.on_change()
        try:
            self._execute(job)
            job.update(state="done")
        except Exception as exc:  # noqa: BLE001 - reported in the UI and `citewise jobs`
            job.update(state="failed", message=str(exc) or type(exc).__name__, trace=traceback.format_exc(limit=3))
        job["finished_at"] = _now()
        with self.lock:
            self.current = None
            self.history = (self.history + [job])[-50:]
            self._save()
        self.on_change()

    def _say(self, job: dict[str, Any]) -> Callable[[str], None]:
        def say(message: str) -> None:
            job["message"] = message

        return say

    # ------------------------------------------------------------------ work
    def _execute(self, job: dict[str, Any]) -> None:
        params = job["params"]
        collection = self.ws.collection(params["collection"])
        say = self._say(job)
        if job["kind"] == "index":
            report = idx.build(self.ws, collection, self.llm, progress=say)
            say(
                f"{report.units} passages from {report.files} files"
                + (f"; skipped {len(report.skipped)}" if report.skipped else "")
            )
            if report.skipped:
                job["skipped"] = report.skipped
            return
        transcriber = self._transcriber(collection, say)
        if job["kind"] == "url":
            written = media.ingest_url(
                self.ws,
                params["url"],
                collection,
                transcribe_audio=transcriber,
                speakers=params.get("speakers"),
                say=say,
            )
            say(f"{len(written)} new transcript(s)")
        elif job["kind"] == "file":
            if transcriber is None:
                raise RuntimeError('Transcription is not installed: pip install "citewise[media]"')
            path = Path(params["path"])
            media.ingest_file(self.ws, path, collection, transcribe_audio=transcriber, speakers=params.get("speakers"))
            if params.get("delete_after"):
                path.unlink(missing_ok=True)
        else:
            raise ValueError(f"unknown job kind {job['kind']}")
        idx.build(self.ws, collection, self.llm, progress=say)

    def _transcriber(
        self, collection, say: Callable[[str], None]
    ) -> Callable[[Path, dict[str, Any]], list[dict]] | None:
        if not transcribe.available():
            return None

        def run(path: Path, options: dict[str, Any]) -> list[dict]:
            device = self._gpu_gate(say)
            return transcribe.transcribe(
                path,
                collection,
                self.ws.settings.jobs,
                device=device,
                voices_path=self.ws.state_dir / "voices.json",
                speakers=options.get("speakers"),
                say=say,
            )

        return run

    def _gpu_gate(self, say: Callable[[str], None]) -> str:
        """Where to transcribe now, after waiting or freeing memory as the policy says."""
        policy = self.ws.settings.jobs.policy.strip().lower()
        if policy == "never":
            raise RuntimeError('Transcription is turned off ([jobs] policy = "never").')
        if policy.startswith("nightly"):
            _wait_for_window(policy.split()[-1], say)
        device = transcription_device(self.ws)
        if device != "cuda":
            return device
        free = hardware.gpu_free_gb()
        if free is not None and free < hardware.TRANSCRIPTION_GB:
            say(f"freeing GPU memory ({free:.1f} GB free): unloading the chat models until the next question")
            try:
                for model in self.llm.chat_backend.loaded():
                    self.llm.chat_backend.unload(model.get("name") or model.get("model", ""))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
            free = hardware.gpu_free_gb()
            if free is not None and free < hardware.TRANSCRIPTION_GB:
                say(f"only {free:.1f} GB of GPU memory free: transcribing on the CPU (slower)")
                return "cpu"
        return device

    # ------------------------------------------------------------------ persistence
    @property
    def _path(self) -> Path:
        return self.ws.state_dir / "jobs.json"

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.history = data.get("history", [])
        for job in data.get("queue", []):  # jobs interrupted by a restart run again
            job["state"] = "queued"
            self.queue.append(job)

    def _save(self) -> None:
        if not self.persist:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        pending = ([self.current] if self.current else []) + self.queue
        self._path.write_text(json.dumps({"queue": pending, "history": self.history}, indent=1), encoding="utf-8")


def _wait_for_window(at: str, say: Callable[[str], None]) -> None:
    try:
        hour, minute = (int(part) for part in at.split(":"))
    except ValueError:
        return
    while True:
        now = datetime.now()
        start = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if start <= now < start + timedelta(hours=4):
            return
        if now >= start + timedelta(hours=4):
            start += timedelta(days=1)
        say(f"waiting for the transcription window at {at} (in {int((start - now).total_seconds() // 60)} min)")
        time.sleep(min(300.0, max(1.0, (start - now).total_seconds())))
