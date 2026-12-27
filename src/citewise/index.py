"""One search index per collection, all built with the same embedding model, so their scores compare.

    .citewise/index/<collection>/units.jsonl    passages
    .citewise/index/<collection>/vectors.npy    unit-length embeddings, one row per passage
    .citewise/index/<collection>/meta.json      model, size, files and when it was built
    .citewise/cache.sqlite                      parsed files and embeddings by content hash

Search is hybrid: semantic (cosine) and lexical (BM25) rankings are fused (reciprocal rank fusion) to
pick candidates; the cosine score is what the global ranker compares across collections.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sqlite3
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from citewise.config import Collection, Workspace
from citewise.ingest import PARSER_VERSION, Unit, parse_file, supported, text_hash
from citewise.llm import LLM

STOPWORDS = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "about",
        "also",
        "any",
        "some",
        "such",
        "very",
        "more",
        "most",
    ]
)


def terms(text: str) -> list[str]:
    out = []
    for token in re.findall(r"[^\W_]{2,}", text.lower()):
        if token in STOPWORDS:
            continue
        out.append(token[:-1] if len(token) > 4 and token.endswith("s") and not token.endswith("ss") else token)
    return out


@dataclass
class Hit:
    unit: Unit
    score: float  # cosine similarity to the question


@dataclass
class BuildReport:
    collection: str
    files: int
    units: int
    embedded: int  # passages embedded now (the rest came from the cache)
    skipped: list[str] = field(default_factory=list)  # files that could not be read


class Cache:
    """Parsed files and embeddings, keyed by content hash, shared by every collection."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.lock = threading.Lock()
        with self.lock, self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS parsed (key TEXT PRIMARY KEY, units TEXT NOT NULL)")
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS vectors (model TEXT, hash TEXT, vector BLOB, PRIMARY KEY (model, hash))"
            )

    def units(self, key: str) -> list[Unit] | None:
        with self.lock:
            row = self.db.execute("SELECT units FROM parsed WHERE key = ?", (key,)).fetchone()
        return [Unit.model_validate(item) for item in json.loads(row[0])] if row else None

    def put_units(self, key: str, units: list[Unit]) -> None:
        with self.lock, self.db:
            self.db.execute("REPLACE INTO parsed VALUES (?, ?)", (key, json.dumps([u.model_dump() for u in units])))

    def vectors(self, model: str, hashes: list[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        with self.lock:
            for start in range(0, len(hashes), 500):
                chunk = hashes[start : start + 500]
                rows = self.db.execute(
                    f"SELECT hash, vector FROM vectors WHERE model = ? AND hash IN ({','.join('?' * len(chunk))})",
                    (model, *chunk),
                ).fetchall()
                found.update({h: np.frombuffer(v, dtype=np.float32) for h, v in rows})
        return found

    def put_vectors(self, model: str, items: dict[str, np.ndarray]) -> None:
        with self.lock, self.db:
            self.db.executemany(
                "REPLACE INTO vectors VALUES (?, ?, ?)",
                [(model, h, v.astype(np.float32).tobytes()) for h, v in items.items()],
            )

    def close(self) -> None:
        self.db.close()


def index_dir(ws: Workspace, name: str) -> Path:
    return ws.state_dir / "index" / name


def collection_files(ws: Workspace, collection: Collection) -> list[Path]:
    folder = ws.data_dir / collection.name
    return sorted(p for p in folder.rglob("*") if p.is_file() and supported(p) and ".trash" not in p.parts)


def build(
    ws: Workspace,
    collection: Collection,
    llm: LLM,
    *,
    force: bool = False,
    progress: Callable[[str], None] | None = None,
) -> BuildReport:
    """Parse and embed one collection. Unchanged files and passages come from the cache."""
    say = progress or (lambda _msg: None)
    cache = Cache(ws.state_dir / "cache.sqlite")
    files = collection_files(ws, collection)
    units: list[Unit] = []
    skipped: list[str] = []
    file_info: dict[str, str] = {}
    settings = ws.settings.retrieval
    for path in files:
        rel = path.relative_to(ws.data_dir).as_posix()
        digest = file_digest(path)
        key = (
            f"{PARSER_VERSION}:{collection.role}:{','.join(collection.speakers)}:{settings.chunk_chars}:{rel}:{digest}"
        )
        cached = None if force else cache.units(key)
        if cached is None:
            try:
                cached = parse_file(path, rel, collection, chunk_chars=settings.chunk_chars)
            except Exception as exc:  # noqa: BLE001 - one bad file must not stop the rest
                skipped.append(f"{rel}: {exc}")
                continue
            cache.put_units(key, cached)
        units += cached
        file_info[rel] = digest
    out = index_dir(ws, collection.name)
    if not units:
        shutil.rmtree(out, ignore_errors=True)  # nothing left to cite
        cache.close()
        return BuildReport(collection.name, len(files), 0, 0, skipped)
    hashes = [text_hash(u.text) for u in units]
    known = {} if force else cache.vectors(llm.embedding_model, list(set(hashes)))
    missing = sorted({h for h in hashes if h not in known})
    by_hash = {text_hash(u.text): u.text for u in units}
    for start in range(0, len(missing), 64):
        batch = missing[start : start + 64]
        say(f"{collection.name}: embedding {start + len(batch)}/{len(missing)} passages")
        vectors = llm.embed([by_hash[h] for h in batch])
        fresh = dict(zip(batch, vectors, strict=True))
        cache.put_vectors(llm.embedding_model, fresh)
        known.update(fresh)
    cache.close()
    matrix = np.vstack([known[h] for h in hashes]).astype(np.float32)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "vectors.tmp.npy"
    np.save(tmp, matrix)
    (out / "units.jsonl.tmp").write_text("\n".join(u.model_dump_json() for u in units) + "\n", encoding="utf-8")
    tmp.replace(out / "vectors.npy")
    (out / "units.jsonl.tmp").replace(out / "units.jsonl")
    meta = {
        "model": llm.embedding_model,
        "dimensions": int(matrix.shape[1]),
        "units": len(units),
        "files": file_info,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return BuildReport(collection.name, len(files), len(units), len(missing), skipped)


def meta(ws: Workspace, name: str) -> dict:
    path = index_dir(ws, name) / "meta.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def stale(ws: Workspace, collection: Collection) -> bool:
    """True when files were added, removed or changed since the index was built."""
    built = meta(ws, collection.name).get("files") or {}
    files = collection_files(ws, collection)
    if {p.relative_to(ws.data_dir).as_posix() for p in files} != set(built):
        return True
    stamp = (index_dir(ws, collection.name) / "meta.json").stat().st_mtime if built else 0.0
    return any(p.stat().st_mtime > stamp for p in files)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Index:
    """A loaded collection index, with BM25 statistics for lexical search."""

    def __init__(self, units: list[Unit], matrix: np.ndarray, model: str) -> None:
        self.units, self.matrix, self.model = units, matrix, model
        self.postings: dict[str, list[tuple[int, int]]] = {}
        self.lengths = np.zeros(len(units), dtype=np.float32)
        for i, unit in enumerate(units):
            counts = Counter(terms(unit.text))
            self.lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                self.postings.setdefault(term, []).append((i, tf))
        self.avg_length = float(self.lengths.mean()) if len(units) else 1.0

    def bm25(self, query: str, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        scores = np.zeros(len(self.units), dtype=np.float32)
        n = len(self.units)
        for term in set(terms(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.lengths[i] / self.avg_length))
        return scores

    def search(self, query: str, vector: np.ndarray, k: int) -> list[Hit]:
        if not self.units:
            return []
        cosine = self.matrix @ vector
        depth = max(k * 5, 50)
        semantic = np.argsort(-cosine)[:depth]
        lexical_scores = self.bm25(query)
        lexical = [i for i in np.argsort(-lexical_scores)[:depth] if lexical_scores[i] > 0]
        fused: dict[int, float] = {}
        for ranking in (semantic, lexical):
            for rank, i in enumerate(ranking, start=1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (60 + rank)
        order = sorted(fused, key=lambda i: (-fused[i], -float(cosine[i])))
        hits: list[Hit] = []
        per_source: dict[str, int] = {}
        for i in order:  # at most 3 candidates per file, so one long document cannot crowd the rest out
            unit = self.units[i]
            if per_source.get(unit.source, 0) >= 3:
                continue
            per_source[unit.source] = per_source.get(unit.source, 0) + 1
            hits.append(Hit(unit, float(cosine[i])))
            if len(hits) >= k:
                break
        return hits


_LOADED: dict[str, tuple[float, Index]] = {}
_LOCK = threading.Lock()


def load(ws: Workspace, name: str) -> Index | None:
    """The collection's index, cached in memory until the files on disk change."""
    folder = index_dir(ws, name)
    vectors, units_path, meta_path = folder / "vectors.npy", folder / "units.jsonl", folder / "meta.json"
    if not (vectors.exists() and units_path.exists() and meta_path.exists()):
        return None
    stamp = meta_path.stat().st_mtime_ns
    key = str(folder)
    with _LOCK:
        cached = _LOADED.get(key)
        if cached and cached[0] == stamp:
            return cached[1]
        info = json.loads(meta_path.read_text(encoding="utf-8"))
        units = [
            Unit.model_validate_json(line)
            for line in units_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        matrix = np.load(vectors)
        if len(units) != matrix.shape[0]:
            return None  # being rebuilt right now
        index = Index(units, matrix, info.get("model", ""))
        _LOADED[key] = (stamp, index)
        return index
