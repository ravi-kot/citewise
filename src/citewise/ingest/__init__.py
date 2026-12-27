"""Turn files into retrieval units: documents (PDF, DOCX, HTML, Markdown, text) and transcripts.

Every unit keeps where it came from (file, page or timestamp, speaker), so an answer can cite it and
the web app can open it at the right place.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, Field

from citewise.config import DOCUMENT_SUFFIXES, Collection

PARSER_VERSION = "1"  # bump when parsing or chunking changes, so cached units are rebuilt
TRANSCRIPT_SUFFIXES = {".srt", ".vtt"}
SUPPORTED_SUFFIXES = DOCUMENT_SUFFIXES | TRANSCRIPT_SUFFIXES


class Unit(BaseModel):
    """One passage in a search index."""

    id: str
    collection: str
    source: str  # file path relative to data/, posix
    title: str
    text: str  # what is embedded and shown to the model
    page: int = 0
    section: str = ""
    start: str = ""  # transcript time, e.g. "01:02:03"
    speaker: str = ""  # main speaker of a transcript chunk
    speakers: list[str] = Field(default_factory=list)
    url: str = ""
    published: str = ""  # ISO date, for recency
    kind: str = "text"  # text | transcript | qa


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def unit_id(*parts: object) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def supported(path: Path) -> bool:
    return (
        path.suffix.lower() in SUPPORTED_SUFFIXES and not path.name.startswith(".") and path.name != "collection.toml"
    )


def parse_file(path: Path, rel: str, collection: Collection, *, chunk_chars: int = 1000) -> list[Unit]:
    """Units for one file. Transcripts (timestamped text, SRT, VTT) keep their speakers and times."""
    from citewise.ingest import documents, transcripts

    suffix = path.suffix.lower()
    if suffix in TRANSCRIPT_SUFFIXES or (suffix in {".txt", ".md"} and transcripts.looks_like_transcript(path)):
        return transcripts.transcript_units(path, rel, collection, chunk_chars=chunk_chars)
    return documents.document_units(path, rel, collection, chunk_chars=chunk_chars)
