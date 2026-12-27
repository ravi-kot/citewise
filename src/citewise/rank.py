"""Global ranking: candidates from every collection compete in one pool.

    score = cosine (comparable: one embedding model for all indexes)
          + the collection's weight                     (owner's material wins close calls)
          + intent boosts read from the question         (rule-based, no model call)
          + a small recency bonus for dated sources
then near-duplicates are dropped (word Jaccard), and maximal marginal relevance picks a varied set,
at most ``max_per_source`` passages per document or video. There is no per-collection quota: a clearly
better match from any collection still wins. Saved knowledge [K] is pinned first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from citewise.config import ROLE_WEIGHTS, RetrievalConfig
from citewise.ingest import Unit
from citewise.ingest.transcripts import NON_PEOPLE

INTENT_BOOSTS: dict[str, dict[str, float]] = {
    "owner": {"primary": 0.04, "transcript": 0.04, "qa_transcript": 0.04, "guest": -0.03},
    "practical": {"qa_transcript": 0.05},
    "video": {"transcript": 0.05, "guest": 0.04, "qa_transcript": 0.04},
    "research": {"external": 0.04, "live": 0.03},
    "recent": {"live": 0.08},
}
NAMED_SPEAKER_BOOST = 0.12
INTENT_PATTERNS = {
    "practical": re.compile(
        r"\b(my client|clients?|should i|how do i|what should|stuck|struggl\w*|help me|my (?:patient|team|student)s?)\b",
        re.I,
    ),
    "video": re.compile(
        r"\b(videos?|lectures?|lessons?|talks?|podcasts?|episodes?|webinars?|calls?|said in|masterclass\w*|interviews?)\b",
        re.I,
    ),
    "research": re.compile(
        r"\b(research|evidence|stud(?:y|ies)|papers?|literature|trials?|meta-analys\w+|systematic review)\b", re.I
    ),
}
RECENT = re.compile(r"\b(latest|recent|newest|new (?:study|studies|research|paper)|current research|20[2-3]\d)\b", re.I)
# Minimum cosine for a candidate, by role: transcripts carry small talk, references are a last resort.
FLOOR_OFFSET = {"transcript": 0.1, "qa_transcript": 0.1, "guest": 0.1, "reference": 0.2, "live": 0.0, "knowledge": 0.15}


@dataclass
class Evidence:
    unit: Unit
    score: float  # cosine
    role: str  # collection role, or "knowledge" / "live"
    letter: str
    collection_title: str
    weight: float = 0.0
    note: str = ""
    cite: str = ""  # e.g. "S1", assigned after ranking
    final: float = 0.0
    words: set[str] = field(default_factory=set, repr=False)


def floor(role: str, cfg: RetrievalConfig) -> float:
    return cfg.min_score + FLOOR_OFFSET.get(role, 0.0)


def routes(question: str, owner: str = "") -> set[str]:
    found = {name for name, pattern in INTENT_PATTERNS.items() if pattern.search(question)}
    owner_parts = [p for p in re.findall(r"[A-Za-z]{4,}", owner) if p.lower() not in {"prof", "professor", "doctor"}]
    owner_pattern = r"\b(you recommend|your (?:view|take|recommendation|approach|advice|opinion))\b"
    if owner_parts:
        owner_pattern = rf"\b({'|'.join(map(re.escape, owner_parts))})\b|" + owner_pattern
    if re.search(owner_pattern, question, re.I):
        found.add("owner")
    if RECENT.search(question):
        found.add("recent")
    return found


def named_speakers(question: str, candidates: list[Evidence]) -> set[str]:
    """People the question names who speak in the candidates (e.g. a guest on a video)."""
    lowered = question.lower()
    names = {s for e in candidates for s in e.unit.speakers if s and not s.startswith(NON_PEOPLE)}
    return {
        n for n in names if any(len(p) > 3 and re.search(rf"\b{re.escape(p.lower())}\b", lowered) for p in n.split())
    }


def _words(unit: Unit) -> set[str]:
    body = unit.text.split("\n", 1)[-1] if unit.kind != "text" else unit.text
    return set(re.findall(r"[^\W\d_]{3,}", body.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _recency(published: str, today: date) -> float:
    try:
        age = (today - date.fromisoformat(published[:10])).days / 365
    except ValueError:
        return 0.0
    return max(0.0, 1 - age / 3)


def rank(
    question: str,
    candidates: list[Evidence],
    cfg: RetrievalConfig,
    *,
    owner: str = "",
    final_k: int | None = None,
    today: date | None = None,
) -> list[Evidence]:
    today = today or date.today()
    final_k = final_k or cfg.top_k
    found = routes(question, owner)
    named = named_speakers(question, candidates)
    for item in candidates:
        value = item.score + (item.weight if item.role not in {"live"} else ROLE_WEIGHTS["live"])
        for route in found:
            value += INTENT_BOOSTS.get(route, {}).get(item.role, 0.0)
        if named & set(item.unit.speakers):
            value += NAMED_SPEAKER_BOOST
        if item.unit.published:
            value += cfg.recency_bonus * _recency(item.unit.published, today)
        item.final = value
        item.words = _words(item.unit)
    pool = sorted(candidates, key=lambda e: -e.final)
    kept: list[Evidence] = []
    for item in pool:  # the same point in two places: keep the better-ranked one
        if not any(_jaccard(item.words, other.words) >= cfg.near_duplicate for other in kept):
            kept.append(item)
    chosen: list[Evidence] = []
    per_source: dict[str, int] = {}
    while kept and len(chosen) < final_k:
        best, best_value = -1, float("-inf")
        for i, item in enumerate(kept):
            if per_source.get(item.unit.source or item.unit.id, 0) >= cfg.max_per_source:
                continue
            similarity = max((_jaccard(item.words, other.words) for other in chosen), default=0.0)
            value = cfg.mmr_lambda * item.final - (1 - cfg.mmr_lambda) * similarity
            if value > best_value:
                best, best_value = i, value
        if best < 0:
            break
        item = kept.pop(best)
        key = item.unit.source or item.unit.id
        per_source[key] = per_source.get(key, 0) + 1
        chosen.append(item)
    return chosen


def assign_citations(evidence: list[Evidence]) -> list[Evidence]:
    counts: dict[str, int] = {}
    for item in evidence:
        counts[item.letter] = counts.get(item.letter, 0) + 1
        item.cite = f"{item.letter}{counts[item.letter]}"
    return evidence
