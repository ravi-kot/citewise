"""Workspace configuration: one ``citewise.toml`` per workspace and an optional ``collection.toml`` per
collection folder. Every setting has a default, so an empty file (or none) works.

    my-kb/
      citewise.toml          assistant, models, server, retrieval, live search, jobs
      data/<collection>/     your files; one search index per folder
        collection.toml      optional: title, citation letter, role, weight
      .citewise/             indexes, caches, chats, knowledge (never commit it)

Environment variables override the file: ``CITEWISE_<SECTION>_<KEY>``, e.g. ``CITEWISE_MODELS_CHAT=qwen3.5:4b``.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

CONFIG_FILE = "citewise.toml"
COLLECTION_FILE = "collection.toml"
STATE_DIR = ".citewise"
DATA_DIR = "data"

DEFAULT_CHAT_MODEL = "qwen3.5:0.8b"  # newest, smallest Qwen (Qwen3.5 Small, March 2026)
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:0.6b"

Role = Literal["primary", "transcript", "qa_transcript", "guest", "reference", "external"]
# How a collection's passages are weighted against each other when all candidates are ranked together.
# The owner's own material wins close calls; a clearly better match from any collection still wins.
ROLE_WEIGHTS: dict[str, float] = {
    "primary": 0.10,
    "transcript": 0.10,
    "qa_transcript": 0.06,
    "external": 0.02,
    "guest": 0.0,
    "reference": -0.03,
    "live": -0.04,
}
ROLE_LETTERS = {
    "primary": "S",
    "transcript": "V",
    "qa_transcript": "C",
    "guest": "G",
    "reference": "R",
    "external": "E",
}
RESERVED_LETTERS = {"K", "W"}  # K: saved knowledge, W: live web/PubMed search
MEDIA_SUFFIXES = {".mp4", ".m4a", ".mp3", ".wav", ".webm", ".mkv", ".mov", ".ogg", ".flac"}
DOCUMENT_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".docx", ".html", ".htm"}


class AssistantConfig(BaseModel):
    name: str = "citewise"
    owner: str = ""  # whose views the primary collections hold, e.g. "Dr. Jane Smith"
    instructions: str = ""  # extra guidance added to every answer prompt


class ModelsConfig(BaseModel):
    backend: Literal["ollama", "openai"] = "ollama"  # openai = any OpenAI-compatible server (vLLM, SGLang, llama.cpp)
    chat: str = DEFAULT_CHAT_MODEL
    thinking: str = ""  # empty: the chat model thinks when asked, if it supports thinking
    embedding: str = DEFAULT_EMBEDDING_MODEL
    base_url: str = "http://127.0.0.1:11434"
    embedding_backend: Literal["", "ollama", "openai"] = ""  # empty: same as backend
    embedding_base_url: str = ""  # empty: same as base_url
    api_key_env: str = ""  # name of the environment variable holding an API key, if the server needs one
    context: int = 8192  # fixed per model so the server never reloads it mid-conversation
    think_context: int = 16384
    think_tokens: int = 3072  # reasoning budget per answer; small models can otherwise reason in circles
    keep_alive: str = "30m"
    timeout: int = 300


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8484


class RetrievalConfig(BaseModel):
    top_k: int = 8
    candidates_per_collection: int = 12
    max_per_source: int = 2
    near_duplicate: float = 0.6
    mmr_lambda: float = 0.8
    recency_bonus: float = 0.02
    min_score: float = 0.3  # documents; transcripts +0.1, reference books +0.2 (see rank.FLOOR_OFFSET)
    chunk_chars: int = 1000
    history_tokens: int = 1500  # conversation memory sent with each question; older turns are summarized


class LiveSearchConfig(BaseModel):
    provider: Literal["", "pubmed"] = ""
    below: float = 0.55  # search live when the best local match scores below this, or the question asks for recent work
    top_k: int = 2


class JobsConfig(BaseModel):
    policy: str = "auto"  # transcription: auto (now, freeing GPU memory if needed) | "nightly 03:00" | never
    whisper_model: str = "large-v3"  # "small" on machines without a 6 GB+ NVIDIA GPU
    device: str = ""  # cuda | cpu; empty: cuda when available
    diarization_model: str = "pyannote/speaker-diarization-community-1"
    cookies_from_browser: str = ""  # e.g. "chrome": read pages you are logged in to (download only)
    watch_hours: int = 6  # how often watched channels and playlists are checked for new videos


class Settings(BaseModel):
    assistant: AssistantConfig = Field(default_factory=AssistantConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    live_search: LiveSearchConfig = Field(default_factory=LiveSearchConfig)
    jobs: JobsConfig = Field(default_factory=JobsConfig)


class Collection(BaseModel):
    name: str  # folder name under data/
    title: str
    letter: str
    role: Role = "primary"
    weight: float = 0.0
    speakers: list[str] = Field(default_factory=list)  # who speaks in unlabelled transcripts
    note: str = ""  # shown in the Library and added to the evidence label


class Workspace:
    """A folder holding citewise.toml, data/ and .citewise/."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.settings = load_settings(self.root)

    @property
    def data_dir(self) -> Path:
        return self.root / DATA_DIR

    @property
    def state_dir(self) -> Path:
        return self.root / STATE_DIR

    @classmethod
    def find(cls, start: Path | None = None) -> Workspace:
        """The workspace containing ``start`` (or the current directory), or CITEWISE_HOME."""
        if os.environ.get("CITEWISE_HOME"):
            return cls(Path(os.environ["CITEWISE_HOME"]))
        here = (start or Path.cwd()).resolve()
        for candidate in (here, *here.parents):
            if (candidate / CONFIG_FILE).is_file():
                return cls(candidate)
        raise FileNotFoundError(f"No {CONFIG_FILE} here or in a parent folder. Create one with: citewise init <folder>")

    def collections(self) -> list[Collection]:
        """One collection per folder in data/, ordered by name; letters are unique."""
        if not self.data_dir.is_dir():
            return []
        found: list[Collection] = []
        used = set(RESERVED_LETTERS)
        for folder in sorted(p for p in self.data_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            found.append(load_collection(folder, used))
            used.add(found[-1].letter)
        return found

    def collection(self, name: str) -> Collection:
        for collection in self.collections():
            if collection.name == name:
                return collection
        raise KeyError(name)


def load_settings(root: Path) -> Settings:
    path = root / CONFIG_FILE
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for key, value in os.environ.items():  # CITEWISE_MODELS_CHAT=... overrides [models] chat
        match = re.fullmatch(r"CITEWISE_([A-Z]+(?:_SEARCH)?)_([A-Z_]+)", key)
        if match and match.group(1).lower() in Settings.model_fields:
            data.setdefault(match.group(1).lower(), {})[match.group(2).lower()] = value
    return Settings.model_validate(data)


def load_collection(folder: Path, used_letters: set[str]) -> Collection:
    path = folder / COLLECTION_FILE
    data: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    role = data.get("role") or guess_role(folder)
    letter = str(data.get("letter") or "").upper()[:1]
    if not letter or letter in used_letters:
        letter = next(
            (c for c in [ROLE_LETTERS.get(role, "S"), *"ABDFHIJLMNOPQTUXYZ"] if c not in used_letters),
            "Z",
        )
    return Collection(
        name=folder.name,
        title=data.get("title") or folder.name.replace("_", " ").replace("-", " ").strip().capitalize(),
        letter=letter,
        role=role,
        weight=float(data.get("weight", ROLE_WEIGHTS.get(role, 0.0))),
        speakers=list(data.get("speakers", [])),
        note=str(data.get("note", "")),
    )


def guess_role(folder: Path) -> str:
    """A sensible role from the folder name when collection.toml does not set one."""
    name = folder.name.lower()
    if any(word in name for word in ("reference", "textbook", "guideline")):
        return "reference"
    if any(word in name for word in ("guest", "interview")):
        return "guest"
    if any(word in name for word in ("call", "q&a", "qa", "office_hours", "office-hours")):
        return "qa_transcript"
    if any(word in name for word in ("video", "lecture", "youtube", "podcast", "talk")):
        return "transcript"
    if any(word in name for word in ("paper", "research", "external", "studies")):
        return "external"
    return "primary"


def write_config(root: Path, *, settings: Settings) -> Path:
    """Write citewise.toml with every section and a comment per setting."""
    s = settings
    text = f"""# citewise workspace settings. Every value has a default; delete a line to use it.
# Environment variables override this file: CITEWISE_<SECTION>_<KEY>, e.g. CITEWISE_MODELS_CHAT=qwen3.5:4b

[assistant]
name = {_q(s.assistant.name)}
owner = {_q(s.assistant.owner)}            # whose views the primary collections hold, e.g. "Dr. Jane Smith"
instructions = {_q(s.assistant.instructions)}     # extra guidance added to every answer

[models]
backend = {_q(s.models.backend)}            # ollama, or openai for vLLM / SGLang / llama.cpp / LM Studio servers
chat = {_q(s.models.chat)}
thinking = {_q(s.models.thinking)}              # empty: the chat model thinks when asked (if it can)
embedding = {_q(s.models.embedding)}
base_url = {_q(s.models.base_url)}
context = {s.models.context}
think_context = {s.models.think_context}
keep_alive = {_q(s.models.keep_alive)}

[server]
host = {_q(s.server.host)}          # 0.0.0.0 to allow other machines; an access token is then required
port = {s.server.port}

[retrieval]
top_k = {s.retrieval.top_k}                    # passages given to the model per answer
max_per_source = {s.retrieval.max_per_source}           # at most this many passages from one document or video
history_tokens = {s.retrieval.history_tokens}       # conversation memory; older turns are summarized

[live_search]
provider = {_q(s.live_search.provider)}               # "pubmed" to search recent papers when local evidence is weak

[jobs]
policy = {_q(s.jobs.policy)}              # transcription: auto (now, freeing GPU memory if needed), "nightly 03:00", or never
whisper_model = {_q(s.jobs.whisper_model)}
cookies_from_browser = {_q(s.jobs.cookies_from_browser)}    # e.g. "chrome" to read videos on pages you are logged in to
"""
    path = root / CONFIG_FILE
    path.write_text(text, encoding="utf-8")
    return path


def _q(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
