"""Answers grounded in the workspace's sources, with every claim cited.

    question -> embed once -> saved knowledge [K] + every collection index + (live search [W])
             -> global rank (rank.py) -> prompt with attribution rules -> model -> citation check

The prompt is ordered for the model server's prompt cache: fixed rules first (system message), then the
conversation, then this question's evidence.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from typing import Any

from citewise import index as idx
from citewise.config import Collection, Workspace
from citewise.ingest.transcripts import NON_PEOPLE, timestamped_url
from citewise.knowledge import Knowledge
from citewise.live import PROVIDERS
from citewise.llm import LLM, ModelError
from citewise.rank import RECENT, Evidence, assign_citations, floor, rank

CITATION = re.compile(r"\[([A-Z]\d+)\]")
_GROUPED = re.compile(r"\[([A-Z]\d+(?:\s*[,;]\s*[A-Z]?\d+)+)\]")
UNCITED_NOTE = (
    "\n\n*No source is cited above: it comes from general knowledge or arithmetic. Check it before relying on it.*"
)
NO_EVIDENCE = "I could not find this in your sources. Add documents that cover it, or rephrase the question."


@dataclass
class Answer:
    text: str
    evidence: list[Evidence] = field(default_factory=list)
    supported: bool = True
    thinking: str = ""
    trace: dict[str, Any] = field(default_factory=dict)

    @property
    def cited(self) -> list[Evidence]:
        used = set(CITATION.findall(self.text))
        return [e for e in self.evidence if e.cite in used]


def normalize_citations(text: str) -> str:
    """[S1, S2] -> [S1][S2]; [S1, 2] -> [S1][S2]: small models often group citations."""

    def split(match: re.Match[str]) -> str:
        parts = [p.strip() for p in re.split(r"[,;]", match.group(1))]
        letter = parts[0][0]
        return "".join(f"[{p if p[0].isalpha() else letter + p}]" for p in parts)

    return _GROUPED.sub(split, text)


def unknown_citations(text: str, evidence: list[Evidence]) -> list[str]:
    return sorted(set(CITATION.findall(text)) - {e.cite for e in evidence})


def clean_citations(text: str, evidence: list[Evidence]) -> str:
    """Normalise the ways small models write citations, then drop what cannot be resolved."""
    valid = {e.cite for e in evidence}

    def parenthesised(match: re.Match[str]) -> str:  # (S1) and (S1, S2) -> [S1][S2] when all are ours
        bracketed = normalize_citations(f"[{match.group(1)}]")
        return bracketed if set(CITATION.findall(bracketed)) <= valid else match.group(0)

    text = re.sub(r"\(([A-Z]\d+(?:\s*[,;]\s*[A-Z]?\d+)*)\)", parenthesised, text)
    text = normalize_citations(text)
    text = re.sub(r"\s*\[(?:[A-Z]|\d{1,2})\](?!\()", "", text)  # bare letters [S] and numbers [1]
    bad = unknown_citations(text, evidence)
    if bad:
        text = re.sub(r"\s*\[(?:" + "|".join(map(re.escape, bad)) + r")\]", "", text)
    text = re.sub(r"(\[[A-Z]\d+\])(?:\s*\1)+", r"\1", text)  # [S1] [S1] -> [S1]
    text = re.sub(r"(?m)^[\s*_-]*(?:\[[A-Z]\d+\][\s*_,-]*)+$", "", text)  # lines that only list citations
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def attach_citations(text: str, evidence: list[Evidence], *, threshold: float = 0.5) -> tuple[str, int]:
    """Cite uncited sentences that clearly restate one passage (most of their content words appear in
    it). Small models often answer correctly but forget the brackets."""
    vocab = {e.cite: set(idx.terms(e.unit.text)) for e in evidence}
    added = 0

    def cite(match: re.Match[str]) -> str:
        nonlocal added
        sentence, end = match.group(1), match.group(2)
        words = set(idx.terms(sentence))
        if CITATION.search(sentence) or len(words) < 5:
            return match.group(0)
        best, overlap = max(
            ((cid, len(words & v) / len(words)) for cid, v in vocab.items()), key=lambda p: p[1], default=("", 0.0)
        )
        if overlap < threshold:
            return match.group(0)
        added += 1
        return f"{sentence.rstrip()} [{best}]{end}"

    lines = []
    for line in text.split("\n"):
        if line.lstrip().startswith(("#", "|", "```")):
            lines.append(line)
            continue
        lines.append(re.sub(r"([^.!?\n]+?)([.!?](?=\s|$)|$)", cite, line))
    return "\n".join(lines), added


class Assistant:
    def __init__(self, ws: Workspace, llm: LLM | None = None) -> None:
        self.ws = ws
        self.llm = llm or LLM(ws.settings.models)
        self.knowledge = Knowledge(ws.state_dir / "knowledge.sqlite")

    # ------------------------------------------------------------------ retrieval
    def indexed(self) -> list[tuple[Collection, idx.Index]]:
        out = []
        for collection in self.ws.collections():
            loaded = idx.load(self.ws, collection.name)
            if loaded is not None and loaded.model == self.llm.embedding_model:
                out.append((collection, loaded))
        return out

    def retrieve(self, question: str, *, query: str = "", force_knowledge: str = "") -> list[Evidence]:
        cfg = self.ws.settings.retrieval
        search = query or question
        vector = self.llm.embed_one(search)  # one query embedding, shared by every index
        pinned = [
            Evidence(unit, score, "knowledge", "K", "Saved knowledge")
            for unit, score in self.knowledge.search(search, vector, self.llm.embedding_model, force=force_knowledge)
        ]
        candidates: list[Evidence] = []
        for collection, loaded in self.indexed():
            for hit in loaded.search(search, vector, cfg.candidates_per_collection):
                if hit.score >= floor(collection.role, cfg):
                    candidates.append(
                        Evidence(
                            hit.unit,
                            hit.score,
                            collection.role,
                            collection.letter,
                            collection.title,
                            collection.weight,
                            collection.note,
                        )
                    )
        live = self.ws.settings.live_search
        best = max((c.score for c in candidates), default=0.0)
        if live.provider in PROVIDERS and (RECENT.search(question) or best < live.below):
            for unit, score in PROVIDERS[live.provider](search, self.llm, live.top_k):
                candidates.append(Evidence(unit, score, "live", "W", "Live search"))
        ranked = rank(
            question, candidates, cfg, owner=self.ws.settings.assistant.owner, final_k=max(cfg.top_k - len(pinned), 1)
        )
        return assign_citations(pinned + ranked)

    def supported(self, question: str, evidence: list[Evidence]) -> bool:
        if not evidence:
            return False
        if any(e.role == "knowledge" for e in evidence) or max(e.score for e in evidence) >= 0.55:
            return True
        wanted = set(idx.terms(question))
        found = set(idx.terms(" ".join(e.unit.text for e in evidence[:5])))
        return len(wanted & found) >= min(2, len(wanted))

    # ------------------------------------------------------------------ answering
    def answer(
        self, question: str, *, history: str = "", think: bool = False, query: str = "", force_knowledge: str = ""
    ) -> Answer:
        evidence = self.retrieve(question, query=query, force_knowledge=force_knowledge)
        if not self.supported(question, evidence):
            return Answer(NO_EVIDENCE, evidence, supported=False)
        system = self.system_prompt()
        prompt = self.user_prompt(question, evidence, history=history)
        try:
            generation = self.llm.generate(prompt, system=system, think=think)
            text = generation.text
            if not CITATION.search(normalize_citations(text)) or unknown_citations(normalize_citations(text), evidence):
                ids = ", ".join(e.cite for e in evidence)
                retry = self.llm.generate(
                    prompt
                    + f"\n\nPut the source ID in square brackets after each claim, like [{evidence[0].cite}]. Valid IDs: {ids}.",
                    system=system,
                    think=think,
                    temperature=0.6 if think else 0.0,
                )
                retry_text = normalize_citations(retry.text)
                if CITATION.search(retry_text) and not unknown_citations(retry_text, evidence):
                    generation, text = retry, retry.text
            text = clean_citations(text, evidence)  # never show an invented source
            text, added = attach_citations(text, evidence)
            trace = {**generation.trace(), **({"citations_added": added} if added else {})}
            if not CITATION.search(text):
                text = text.strip() + UNCITED_NOTE
            return Answer(text.strip(), evidence, True, generation.thinking, trace)
        except ModelError as exc:
            lines = [f"The model is not available ({exc}). The closest passages:", ""]
            lines += [f"[{e.cite}] {e.unit.title}: {e.unit.text.split(chr(10), 1)[-1][:300]}" for e in evidence[:3]]
            return Answer("\n".join(lines), evidence, True)

    def system_prompt(self) -> str:
        a = self.ws.settings.assistant
        owner = a.owner or "the user"
        collections = self.ws.collections()
        roles = {c.role for c in collections}
        order = ["saved knowledge (current; it overrides older sources)"] + [
            c.title for c in sorted(collections, key=lambda c: -c.weight)
        ]
        if self.ws.settings.live_search.provider:
            order.append("live search results")
        whose = f"{a.owner}'s" if a.owner else "the user's"
        rules = [
            f"You are {a.name}, an assistant that answers from {whose} sources, which are supplied with each question.",
            "Answer using only the evidence given. If it does not answer the question, say what is missing.",
            "After each claim, put the ID of the passage that supports it in square brackets, exactly as shown before the passage, "
            "for example [S1] or [V2]. Never cite an ID that is not listed.",
            "Prefer sources in this order unless a later one answers the question clearly better: "
            + "; ".join(order)
            + ".",
            "If sources disagree, say so and give both positions with their dates; when the same person changed their view, prefer the newer and say so.",
            "Arithmetic, unit conversions and standard formulas may be used without a citation: show the working and state any assumption.",
        ]
        if roles & {"transcript", "qa_transcript", "guest"}:
            rules.append(
                "Transcript evidence starts each line with who said it. Attribute claims to that person "
                '("X said in the video ..."). Transcripts are automatic speech-to-text: paraphrase, quote at most one short '
                "sentence, and skip garbled numbers rather than repeating them."
            )
        if "guest" in roles:
            rules.append(
                f"A guest's words are the guest's views, never {owner}'s, even when {owner} hosted the session."
            )
        if "qa_transcript" in roles:
            rules.append(
                "Q&A evidence is advice given to one person for their situation: present it in that context, not as a rule for everyone. An audience member's words are a question, not advice."
            )
        if "external" in roles or self.ws.settings.live_search.provider:
            rules.append(f"External research and live results are not {owner}'s own view: do not imply endorsement.")
        rules.append(
            "Style: match the depth to the question. A plan or how-to gets a one-line summary, ### headings and numbered steps; "
            "a simple question gets a few clear sentences. Use Markdown. Do not add a sources list or a closing summary that repeats the answer."
        )
        if a.instructions.strip():
            rules.append(a.instructions.strip())
        return "\n".join(f"- {rule}" for rule in rules)

    def user_prompt(self, question: str, evidence: list[Evidence], *, history: str = "") -> str:
        blocks = [f"[{e.cite}] {self.label(e)}\n{e.unit.text[:1200]}" for e in evidence]
        conversation = (
            f"Conversation so far (context only; never cite it):\n{history.strip()}\n\n" if history.strip() else ""
        )
        ids = ", ".join(e.cite for e in evidence)
        saved = [e.cite for e in evidence if e.role == "knowledge"]
        lead = (
            f"\n{' and '.join(saved)}: knowledge the user saved and confirmed. Start from it and cite it."
            if saved
            else ""
        )
        return (
            f"{conversation}Evidence:\n\n"
            + "\n\n".join(blocks)
            + f"\n\nQuestion: {question}\n\nCite with these IDs: {ids}.{lead}\nAnswer:"
        )

    def label(self, e: Evidence) -> str:
        """Where a passage is from and how to treat it, for the model."""
        owner = self.ws.settings.assistant.owner or "the user"
        u = e.unit
        people = ", ".join(s for s in u.speakers if not s.startswith(NON_PEOPLE)) or "unknown speaker"
        where = ", ".join(
            p
            for p in (
                f"page {u.page}" if u.page else "",
                f"at {u.start}" if u.start else "",
                u.section if u.kind == "text" else "",
                u.published,
            )
            if p
        )
        role = {
            "knowledge": f"saved knowledge confirmed by {owner}; current guidance",
            "primary": f"{owner}'s own material" if self.ws.settings.assistant.owner else "primary source",
            "transcript": f"video/audio transcript; speakers: {people}",
            "qa_transcript": f"Q&A recording; advice for one person's situation; speakers: {people}",
            "guest": f"guest session; speakers: {people}; a guest's views are not {owner}'s",
            "external": f"external evidence; not necessarily {owner}'s view",
            "reference": "general reference; use only for basics the other sources do not cover",
            "live": "found by live search; not reviewed; say so if you use it",
        }.get(e.role, e.role)
        note = f"; {e.note}" if e.note else ""
        return f"{u.title}{f' ({where})' if where else ''} - {e.collection_title}: {role}{note}"

    # ------------------------------------------------------------------ conversation memory
    def summarize(self, summary: str, transcript: str) -> str:
        prompt = textwrap.dedent(
            f"""
            Update the running summary of a conversation between a user and their research assistant.
            Keep the user's goals, the people and numbers discussed, decisions and open questions.
            At most 180 words, plain sentences, no citations.

            Current summary:
            {summary or "(none)"}

            New messages:
            {transcript}

            Updated summary:
            """
        ).strip()
        try:
            return self.llm.generate(prompt, temperature=0).text.strip()
        except ModelError:
            return ""


def source_card(e: Evidence) -> dict[str, Any]:
    """What the web app and API show for one piece of evidence."""
    u = e.unit
    body = u.text.split("\n", 1)[-1] if u.kind != "text" else u.text
    return {
        "id": e.cite,
        "title": u.title,
        "collection": e.collection_title,
        "role": e.role,
        "page": u.page,
        "timestamp": u.start,
        "url": timestamped_url(u.url, u.start) if u.start else u.url,
        "path": u.source,
        "speakers": [s for s in u.speakers if not s.startswith(NON_PEOPLE)],
        "published": u.published,
        "quote": body[:600],
        "score": round(e.score, 3),
        "knowledge_id": u.id if e.role == "knowledge" else "",
    }
