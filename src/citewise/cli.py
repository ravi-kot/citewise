"""citewise command line.

citewise init my-kb          set up a workspace for this machine (models, folders, settings)
citewise add <file|url> ...  add documents, videos, YouTube links or folders
citewise serve               web app and API at http://127.0.0.1:8484
citewise ask "question"      answer in the terminal, with sources
citewise doctor              check everything and print the fix for each problem
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from citewise import __version__, hardware
from citewise import index as idx
from citewise.config import (
    CONFIG_FILE,
    DATA_DIR,
    MEDIA_SUFFIXES,
    STATE_DIR,
    Settings,
    Workspace,
    write_config,
)
from citewise.llm import LLM, ModelError

DEMO_GUIDE = """---
title: citewise quick guide
---
# citewise quick guide

## What citewise does
citewise answers questions from your own documents, videos and notes, and cites the exact page or
moment for every claim. Everything runs on your machine: the models run locally through Ollama, or
through an OpenAI-compatible server such as vLLM or SGLang.

## Adding material
Put files in a folder under data/, one folder per collection. PDF, Word, HTML, Markdown, plain text
and subtitle files are read directly. To add a YouTube video, playlist or channel, run
citewise add followed by the link; its captions are used, so no GPU is needed. Other videos and audio
files are transcribed on your machine after installing the media extra.

## Collections and citations
Each folder under data/ is a collection with its own search index and citation letter, for example
[S1] for documents or [V2] for video transcripts. A collection.toml file in the folder can set the
title, the letter, the role (primary, transcript, qa_transcript, guest, reference or external) and a
weight. Saved knowledge is always cited as [K] and comes first.

## Saved knowledge
In the web app, switch on Update knowledge and type a correction. You review it before it is saved;
if it contradicts something already saved you choose to replace it or keep both. The last question is
then answered again with the new knowledge.
"""


def _out(text: str = "") -> None:
    print(text, flush=True)


def _ask(question: str, *, yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        return False
    reply = input(f"{question} [Y/n] ").strip().lower()
    return reply in {"", "y", "yes"}


def _workspace(args: argparse.Namespace) -> Workspace:
    try:
        return Workspace.find(Path(args.workspace) if getattr(args, "workspace", None) else None)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from None


# ---------------------------------------------------------------------------------------- init
def cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.directory).resolve()
    if (root / CONFIG_FILE).exists() and not args.force:
        _out(f"{root / CONFIG_FILE} already exists. Use --force to rewrite it (your data is kept).")
        return 1
    hw = hardware.detect()
    profile = hardware.recommend(hw)
    gpu = hw.gpu
    _out(f"citewise {__version__}: setting up {root}")
    _out(f"  machine   {hw.os} {hw.arch}, {hw.cpus} CPUs, {hw.ram_gb:.0f} GB RAM, {hw.disk_free_gb:.0f} GB free disk")
    _out(f"  GPU       {f'{gpu.name} ({gpu.memory_gb:.0f} GB)' if gpu else 'none (CPU only)'}")
    settings = Settings()
    settings.assistant.name = args.name or "citewise"
    settings.assistant.owner = args.owner or ""
    settings.models.backend = "openai" if args.backend in {"openai", "vllm", "sglang"} else "ollama"
    if settings.models.backend == "openai":
        settings.models.base_url = args.base_url or "http://127.0.0.1:8000/v1"
        settings.models.chat = args.model or profile.hf_model
        settings.models.embedding = args.embedding_model or "Qwen/Qwen3-Embedding-0.6B"
    else:
        settings.models.base_url = args.base_url or os.environ.get("OLLAMA_HOST_URL") or "http://127.0.0.1:11434"
        settings.models.chat = args.model or profile.chat_model
        settings.models.embedding = args.embedding_model or settings.models.embedding
    settings.models.context, settings.models.think_context = profile.context, profile.think_context
    settings.jobs.whisper_model = profile.whisper_model
    root.mkdir(parents=True, exist_ok=True)
    data = root / DATA_DIR
    if not data.exists():
        (data / "documents").mkdir(parents=True)
    if args.demo:
        (data / "documents" / "citewise-guide.md").write_text(DEMO_GUIDE, encoding="utf-8")
    write_config(root, settings=settings)
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text(f"{STATE_DIR}/\n", encoding="utf-8")
    _out(f"  backend   {settings.models.backend} at {settings.models.base_url}")
    _out(f"  models    chat {settings.models.chat}, embeddings {settings.models.embedding}")
    if profile.larger_models and settings.models.backend == "ollama":
        _out(
            f"  tip       this machine can also run {', '.join(profile.larger_models)} (better answers, slower): "
            f"citewise models use {profile.larger_models[-1]}"
        )
    for note in profile.notes:
        _out(f"  note      {note}")
    ready = _prepare_backend(Workspace(root), yes=args.yes, pull=not args.no_pull)
    _out("")
    _out("Next:")
    if root != Path.cwd().resolve():
        _out(f"  cd {root}")
    _out("  citewise add <files, folders or links>     # or copy files into data/<folder>/")
    _out("  citewise serve                             # web app at http://127.0.0.1:8484")
    if not ready:
        _out("  citewise doctor                            # shows what is still missing")
    return 0


def _prepare_backend(ws: Workspace, *, yes: bool, pull: bool) -> bool:
    cfg = ws.settings.models
    llm = LLM(cfg)
    if cfg.backend == "openai":
        try:
            _out(f"  server    reachable; serves {', '.join(llm.chat_backend.models()[:3]) or 'no models'}")
            return True
        except ModelError:
            _out(f"  server    not reachable at {cfg.base_url}. Start it, e.g.:")
            _out(
                f"            vllm serve {cfg.chat} --port 8000        (or: python -m sglang.launch_server --model-path {cfg.chat} --port 8000)"
            )
            return False
    if not _ollama_running(llm):
        if not shutil.which("ollama"):
            command = _ollama_install_command()
            _out("  ollama    not installed. citewise uses Ollama to run the models locally.")
            if command and _ask(f"  Install Ollama now with `{' '.join(command)}`?", yes=yes):
                subprocess.run(command, check=False)
            else:
                _out("            install it from https://ollama.com/download, then run: citewise models pull")
                return False
        if not _ollama_running(llm):
            _out(
                "  ollama    installed but not running. Start it (open the Ollama app, or run `ollama serve`), then: citewise models pull"
            )
            return False
    if not pull:
        return True
    return _pull_models(llm, [cfg.chat, cfg.embedding], yes=yes)


def _ollama_running(llm: LLM) -> bool:
    try:
        llm.chat_backend.models()
        return True
    except ModelError:
        return False


def _ollama_install_command() -> list[str] | None:
    system = platform.system()
    if system == "Windows" and shutil.which("winget"):
        return ["winget", "install", "--id", "Ollama.Ollama", "-e", "--accept-source-agreements"]
    if system == "Darwin" and shutil.which("brew"):
        return ["brew", "install", "ollama"]
    if system == "Linux" and shutil.which("curl"):
        return ["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"]
    return None


def _pull_models(llm: LLM, models: list[str], *, yes: bool) -> bool:
    have = set(llm.chat_backend.models())
    missing = [m for m in dict.fromkeys(models) if m not in have and f"{m}:latest" not in have]
    if not missing:
        _out(f"  models    ready ({', '.join(dict.fromkeys(models))})")
        return True
    if not _ask(f"  Download {', '.join(missing)} (about 1-2 GB)?", yes=yes):
        _out("            later: citewise models pull")
        return False
    for model in missing:

        def progress(status: str, model: str = model, last: list[float] = [0.0]) -> None:  # noqa: B006 - per-model timer
            if time.monotonic() - last[0] > 2 or status.startswith("success"):
                _out(f"  pulling   {model}: {status}")
                last[0] = time.monotonic()

        try:
            llm.chat_backend.pull(model, progress)
        except ModelError as exc:
            _out(f"  error     {exc}")
            return False
    return True


# ---------------------------------------------------------------------------------------- doctor
def cmd_doctor(args: argparse.Namespace) -> int:
    checks: list[dict[str, str]] = []

    def check(name: str, status: str, detail: str, fix: str = "") -> None:
        checks.append({"check": name, "status": status, "detail": detail, "fix": fix})

    py = sys.version_info
    check(
        "python",
        "ok" if py >= (3, 10) else "fail",
        platform.python_version(),
        "" if py >= (3, 10) else "install Python 3.10 or newer",
    )
    hw = hardware.detect()
    profile = hardware.recommend(hw)
    gpu = hw.gpu
    check(
        "hardware",
        "ok",
        f"{hw.os} {hw.arch}, {hw.ram_gb:.0f} GB RAM, "
        + (f"{gpu.name} {gpu.memory_gb:.0f} GB ({gpu.free_gb:.0f} GB free)" if gpu else "no GPU"),
    )
    try:
        ws = Workspace.find(Path(args.workspace) if args.workspace else None)
    except FileNotFoundError:
        check("workspace", "fail", "no citewise.toml here or above", "citewise init <folder>")
        return _report(checks, args.json)
    check("workspace", "ok", str(ws.root))
    cfg = ws.settings.models
    llm = LLM(cfg)
    try:
        available = llm.chat_backend.models()
        check("backend", "ok", f"{cfg.backend} at {cfg.base_url}")
    except ModelError:
        fix = (
            "start Ollama (open the app, or run `ollama serve`)"
            if cfg.backend == "ollama"
            else f"start your server at {cfg.base_url}"
        )
        check("backend", "fail", f"{cfg.backend} not reachable at {cfg.base_url}", fix)
        available = None
    if available is not None:
        for role, model in (("chat model", cfg.chat), ("embedding model", cfg.embedding)):
            present = model in available or f"{model}:latest" in available or cfg.backend == "openai" and not available
            check(
                role,
                "ok" if present else "fail",
                model,
                ""
                if present
                else ("citewise models pull" if cfg.backend == "ollama" else f"serve {model} on {cfg.base_url}"),
            )
        if profile.larger_models and cfg.chat == hardware.CHAT_MODELS[0][0] and cfg.backend == "ollama":
            check(
                "model size",
                "info",
                f"{cfg.chat} is the smallest model; this machine can run {', '.join(profile.larger_models)}",
                f"citewise models use {profile.larger_models[-1]}",
            )
    collections = ws.collections()
    if not collections:
        check("library", "warn", f"no folders in {ws.data_dir}", "citewise add <files or links>")
    for c in collections:
        files = len(idx.collection_files(ws, c))
        info = idx.meta(ws, c.name)
        if not files:
            check(f"[{c.letter}] {c.name}", "warn", "empty folder", f"add files to {ws.data_dir / c.name}")
        elif not info:
            check(f"[{c.letter}] {c.name}", "warn", f"{files} files, not indexed yet", "citewise index")
        elif info.get("model") != cfg.embedding:
            check(f"[{c.letter}] {c.name}", "warn", f"indexed with {info.get('model')}", "citewise index --force")
        else:
            stale = idx.stale(ws, c)
            check(
                f"[{c.letter}] {c.name}",
                "warn" if stale else "ok",
                f"{info.get('units', 0)} passages from {files} files ({c.role})" + (", files changed" if stale else ""),
                "citewise index" if stale else "",
            )
    from citewise.ingest import transcribe

    if transcribe.available():
        token = None
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:  # noqa: BLE001
            pass
        check(
            "media",
            "ok" if token else "warn",
            "transcription installed" + ("" if token else "; speaker labels need a Hugging Face login"),
            ""
            if token
            else "accept the terms of pyannote/speaker-diarization-community-1 on huggingface.co, then: hf auth login",
        )
    else:
        check(
            "media",
            "info",
            "transcription not installed (YouTube captions still work)",
            'pip install "citewise[media]"',
        )
    port = ws.settings.server.port
    with socket.socket() as sock:
        busy = sock.connect_ex(("127.0.0.1", port)) == 0
    check(
        "port",
        "info" if busy else "ok",
        f"{port} {'in use (citewise may already be running)' if busy else 'free'}",
        "citewise serve --port <other>" if busy else "",
    )
    return _report(checks, args.json)


def _report(checks: list[dict[str, str]], as_json: bool) -> int:
    failed = any(c["status"] == "fail" for c in checks)
    if as_json:
        _out(json.dumps({"ok": not failed, "checks": checks}, indent=1))
    else:
        marks = {"ok": "ok  ", "warn": "warn", "fail": "FAIL", "info": "info"}
        for c in checks:
            _out(f"{marks[c['status']]}  {c['check']:<18} {c['detail']}")
            if c["fix"]:
                _out(f"      {'':<18} fix: {c['fix']}")
        _out(
            "\nAll required checks passed."
            if not failed
            else "\nFix the FAIL lines above, then run citewise doctor again."
        )
    return 1 if failed else 0


# ---------------------------------------------------------------------------------------- add / index
def cmd_add(args: argparse.Namespace) -> int:
    from citewise.ingest import supported
    from citewise.ingest.media import is_url
    from citewise.jobs import Jobs

    ws = _workspace(args)
    name = args.to or _default_collection(ws)
    folder = ws.data_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    ws.collection(name)  # validates the folder name
    speakers = [s.strip() for s in (args.speakers or "").split(",") if s.strip()]
    llm = LLM(ws.settings.models)
    jobs = Jobs(ws, llm, persist=False)
    copied = 0
    for source in args.sources:
        if is_url(source):
            if args.watch:
                from citewise.ingest.media import Registry

                Registry(ws).watch(source, name)
            jobs.enqueue("url", url=source, collection=name, speakers=speakers)
            continue
        path = Path(source).expanduser()
        if not path.exists():
            _out(f"skip  {source}: not found")
            continue
        for item in [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file()):
            if not (supported(item) or item.suffix.lower() in MEDIA_SUFFIXES):
                continue
            target = folder / (item.relative_to(path) if path.is_dir() else item.name)
            if item.resolve() != target.resolve():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)
            copied += 1
            if item.suffix.lower() in MEDIA_SUFFIXES:
                jobs.enqueue("file", path=str(target), collection=name, speakers=speakers)
    jobs.enqueue("index", collection=name)
    if copied:
        _out(f"copied {copied} file(s) into {folder}")
    return _run_jobs(jobs)


def _default_collection(ws: Workspace) -> str:
    collections = ws.collections()
    if len(collections) == 1:
        return collections[0].name
    names = [c.name for c in collections]
    return "documents" if "documents" in names or not names else names[0]


def _run_jobs(jobs) -> int:
    """Run the queued jobs here, printing progress, then the workspace status."""
    import threading

    done = threading.Event()

    def watch() -> None:
        last = ""
        while not done.is_set():
            current = jobs.current
            message = f"{current['kind']}: {current['message']}" if current and current.get("message") else ""
            if message and message != last:
                _out(f"  {message}")
                last = message
            done.wait(1)

    threading.Thread(target=watch, daemon=True).start()
    finished = jobs.run_pending()
    done.set()
    failed = [job for job in finished if job["state"] == "failed"]
    for job in failed:
        _out(f"FAIL  {job['kind']} {json.dumps(job['params'])}: {job['message']}")
    _out(cmd_status_text(jobs.ws))
    return 1 if failed else 0


def cmd_index(args: argparse.Namespace) -> int:
    from citewise.ingest import media
    from citewise.jobs import Jobs

    ws = _workspace(args)
    llm = LLM(ws.settings.models)
    jobs = Jobs(ws, llm, persist=False)
    wanted = set(args.collections)
    chosen = [c for c in ws.collections() if not wanted or c.name in wanted]
    for name in wanted - {c.name for c in chosen}:
        _out(f"skip  {name}: no folder data/{name}")
    for collection in chosen:
        for path in media.untranscribed(ws, collection):
            jobs.enqueue("file", path=str(path), collection=collection.name)
    if not args.offline:
        for item in media.Registry(ws).watched:
            if item["collection"] in {c.name for c in chosen}:
                jobs.enqueue("url", url=item["url"], collection=item["collection"])
    if args.force:
        for collection in chosen:
            _out(f"  rebuilding {collection.name} from scratch")
            idx.build(ws, collection, llm, force=True, progress=lambda m: _out(f"  {m}"))
    else:
        for collection in chosen:
            jobs.enqueue("index", collection=collection.name)
    return _run_jobs(jobs)


# ---------------------------------------------------------------------------------------- status / jobs
def _status(ws: Workspace) -> dict[str, Any]:
    from citewise.knowledge import Knowledge

    rows = []
    for c in ws.collections():
        info = idx.meta(ws, c.name)
        rows.append(
            {
                "name": c.name,
                "title": c.title,
                "letter": c.letter,
                "role": c.role,
                "files": len(idx.collection_files(ws, c)),
                "passages": info.get("units", 0),
                "built_at": info.get("built_at", ""),
                "stale": idx.stale(ws, c) if info else bool(idx.collection_files(ws, c)),
            }
        )
    knowledge = (
        len(Knowledge(ws.state_dir / "knowledge.sqlite").items()) if (ws.state_dir / "knowledge.sqlite").exists() else 0
    )
    return {
        "workspace": str(ws.root),
        "models": {"chat": ws.settings.models.chat, "embedding": ws.settings.models.embedding},
        "collections": rows,
        "saved_knowledge": knowledge,
    }


def cmd_status_text(ws: Workspace) -> str:
    data = _status(ws)
    lines = [f"\n{data['workspace']}  (chat {data['models']['chat']}, embeddings {data['models']['embedding']})"]
    for r in data["collections"]:
        state = "needs `citewise index`" if r["stale"] else "up to date"
        lines.append(
            f"  [{r['letter']}] {r['name']:<22} {r['role']:<14} {r['files']:>4} files {r['passages']:>6} passages  {state}"
        )
    lines.append(f"  [K] saved knowledge        {data['saved_knowledge']} item(s)")
    return "\n".join(lines)


def cmd_status(args: argparse.Namespace) -> int:
    ws = _workspace(args)
    _out(json.dumps(_status(ws), indent=1) if args.json else cmd_status_text(ws))
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    from citewise.jobs import Jobs

    ws = _workspace(args)
    jobs = Jobs(ws, LLM(ws.settings.models))
    if args.run:
        return _run_jobs(jobs)
    status = jobs.status()
    if args.json:
        _out(json.dumps(status, indent=1))
        return 0
    rows = status["queue"] + status["recent"]
    if not rows:
        _out("No jobs yet.")
    for job in rows:
        _out(f"{job['state']:<8} {job['kind']:<6} {json.dumps(job['params'])[:90]}  {job.get('message', '')[:80]}")
    return 0


# ---------------------------------------------------------------------------------------- ask / serve
def cmd_ask(args: argparse.Namespace) -> int:
    from citewise.answer import Assistant, source_card

    ws = _workspace(args)
    assistant = Assistant(ws)
    if not assistant.indexed():
        _out("Nothing is indexed yet: add files with `citewise add`, then try again.")
        return 1
    question = " ".join(args.question)
    answer = assistant.answer(question, think=args.think)
    cited = answer.cited
    if args.json:
        _out(
            json.dumps(
                {
                    "answer": answer.text,
                    "supported": answer.supported,
                    "sources": [source_card(e) for e in cited],
                    "trace": answer.trace,
                },
                indent=1,
            )
        )
        return 0 if answer.supported else 2
    _out(answer.text)
    if cited and not args.no_sources:
        _out("\nSources:")
        for e in cited:
            u = e.unit
            where = f"p. {u.page}" if u.page else (f"at {u.start}" if u.start else "")
            link = f"  {source_card(e)['url']}" if u.url else ""
            _out(f"  [{e.cite}] {u.title}{f', {where}' if where else ''} ({e.collection_title}){link}")
    return 0 if answer.supported else 2


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from citewise.server.app import create_app
    from citewise.server.service import Service

    ws = _workspace(args)
    host = args.host or ws.settings.server.host
    port = args.port or ws.settings.server.port
    token_path = ws.state_dir / "token"
    if args.show_token:
        _out(
            token_path.read_text(encoding="utf-8").strip()
            if token_path.exists()
            else "No token yet: it is created the first time the server is shared (--host 0.0.0.0) or started with --token."
        )
        return 0
    local = host in {"127.0.0.1", "localhost", "::1"}
    tokens: frozenset[str] = frozenset()
    if not local or args.token:
        if not token_path.exists():
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(secrets.token_urlsafe(24), encoding="utf-8")
            _out(f"Access token (also in {token_path}): {token_path.read_text(encoding='utf-8').strip()}")
        tokens = frozenset({token_path.read_text(encoding="utf-8").strip()})
    service = Service(ws)
    service.start_background()
    url = f"http://{'127.0.0.1' if host in {'0.0.0.0', '::'} else host}:{port}"
    _out(f"citewise {__version__}: {ws.settings.assistant.name} at {url}  (API: {url}/v1, Ctrl+C to stop)")
    if not args.no_browser and sys.stdout.isatty() and local:
        import threading
        import webbrowser

        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(create_app(service, tokens=tokens), host=host, port=port, log_level="warning")
    return 0


# ---------------------------------------------------------------------------------------- models / voices
def cmd_models(args: argparse.Namespace) -> int:
    ws = _workspace(args)
    cfg = ws.settings.models
    llm = LLM(cfg)
    if args.action == "pull":
        if cfg.backend != "ollama":
            _out("The OpenAI-compatible server loads its own models; nothing to pull.")
            return 0
        return 0 if _pull_models(llm, args.names or [cfg.chat, cfg.embedding], yes=True) else 1
    if args.action == "use":
        if not args.names:
            raise SystemExit("usage: citewise models use <chat model>")
        text = (ws.root / CONFIG_FILE).read_text(encoding="utf-8")
        import re

        updated = re.sub(r'(?m)^chat = ".*?"', f'chat = "{args.names[0]}"', text, count=1)
        (ws.root / CONFIG_FILE).write_text(updated, encoding="utf-8")
        _out(f"Chat model set to {args.names[0]} in {ws.root / CONFIG_FILE}.")
        return 0 if cfg.backend != "ollama" or _pull_models(llm, [args.names[0]], yes=args.yes) else 1
    profile = hardware.recommend(hardware.detect())
    try:
        installed = llm.chat_backend.models()
    except ModelError as exc:
        installed = []
        _out(f"(backend not reachable: {exc})")
    _out(f"configured: chat {cfg.chat}, embeddings {cfg.embedding}, backend {cfg.backend}")
    _out("Qwen3.5 chat models (smallest first):")
    for tag, hf, need in hardware.CHAT_MODELS:
        fits = tag == hardware.CHAT_MODELS[0][0] or tag in profile.larger_models
        _out(
            f"  {tag:<14} {hf:<20} needs ~{need:.0f} GB  {'fits this machine' if fits else 'too large here'}{'  (installed)' if tag in installed else ''}"
        )
    return 0


def cmd_voices(args: argparse.Namespace) -> int:
    from citewise.ingest import transcribe
    from citewise.jobs import transcription_device

    ws = _workspace(args)
    path = ws.state_dir / "voices.json"
    if args.action == "list":
        voices = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        _out("\n".join(voices) if voices else 'No reference voices yet: citewise voices add "Name" sample.mp3')
        return 0
    if args.action == "remove":
        voices = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        voices.pop(args.name, None)
        path.write_text(json.dumps(voices), encoding="utf-8")
        return 0
    seconds = transcribe.add_voice(args.name, Path(args.sample), path, ws.settings.jobs, transcription_device(ws))
    _out(f"Saved the voice of {args.name} ({seconds / 60:.1f} min of speech). New transcriptions will name them.")
    return 0


# ---------------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citewise", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"citewise {__version__}")
    parser.add_argument(
        "-w", "--workspace", help="workspace folder (default: the current folder or a parent; or $CITEWISE_HOME)"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p = sub.add_parser("init", help="set up a workspace for this machine")
    p.add_argument("directory", nargs="?", default=".")
    p.add_argument("--name", help="assistant name shown in the web app")
    p.add_argument("--owner", help='whose views the main documents hold, e.g. "Dr. Jane Smith"')
    p.add_argument("--backend", choices=["ollama", "openai", "vllm", "sglang"], default="ollama")
    p.add_argument(
        "--base-url",
        help="model server URL (default Ollama http://127.0.0.1:11434; vLLM/SGLang http://127.0.0.1:8000/v1)",
    )
    p.add_argument("--model", help="chat model (default: qwen3.5:0.8b)")
    p.add_argument("--embedding-model", help="embedding model (default: qwen3-embedding:0.6b)")
    p.add_argument("--demo", action="store_true", help="add a short guide document so you can try it at once")
    p.add_argument("--no-pull", action="store_true", help="do not download models now")
    p.add_argument("-y", "--yes", action="store_true", help="answer yes to every question (install, download)")
    p.add_argument("--force", action="store_true", help="rewrite citewise.toml if it exists")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("doctor", help="check the setup and print a fix for each problem")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("add", help="add files, folders or links (YouTube, video pages) and index them")
    p.add_argument("sources", nargs="+", help="files, folders or http(s) links")
    p.add_argument("--to", help="library folder (collection) to add to; created if missing")
    p.add_argument("--speakers", help="comma-separated speaker names for these recordings")
    p.add_argument("--watch", action="store_true", help="keep checking a channel or playlist for new videos")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("index", help="(re)build search indexes; transcribe new media; check watched channels")
    p.add_argument("collections", nargs="*")
    p.add_argument("--force", action="store_true", help="re-parse and re-embed everything")
    p.add_argument("--offline", action="store_true", help="do not check watched channels")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("status", help="collections, passages and saved knowledge")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("ask", help="answer a question in the terminal")
    p.add_argument("question", nargs="+")
    p.add_argument("--think", action="store_true", help="reason step by step first (slower)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-sources", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="start the web app and the OpenAI-compatible API")
    p.add_argument("--host", help="127.0.0.1 (default) or 0.0.0.0 to allow other machines (a token is then required)")
    p.add_argument("--port", type=int)
    p.add_argument("--token", action="store_true", help="require the access token even on this machine")
    p.add_argument("--show-token", action="store_true", help="print the access token and exit")
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("models", help="list, download or switch models")
    p.add_argument("action", nargs="?", choices=["list", "pull", "use"], default="list")
    p.add_argument("names", nargs="*")
    p.add_argument("-y", "--yes", action="store_true")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("jobs", help="show library jobs (indexing, transcription)")
    p.add_argument("--run", action="store_true", help="run queued jobs now, in this terminal")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_jobs)

    p = sub.add_parser("voices", help="reference voices used to name speakers in transcripts")
    p.add_argument("action", choices=["add", "list", "remove"])
    p.add_argument("name", nargs="?")
    p.add_argument("sample", nargs="?", help="audio or video where this person is the main speaker")
    p.set_defaults(func=cmd_voices)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    args = build_parser().parse_args(argv)
    if args.command == "voices" and args.action in {"add", "remove"} and not args.name:
        raise SystemExit('usage: citewise voices add "Name" sample.mp3')
    try:
        return int(args.func(args) or 0)
    except ModelError as exc:
        print(f"error: {exc}\nRun `citewise doctor` to see what is missing.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
