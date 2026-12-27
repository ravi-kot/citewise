"""Shared fixtures: a workspace in a temp folder and a deterministic fake model backend (no Ollama needed)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from citewise.config import Settings, Workspace, write_config
from citewise.index import terms
from citewise.llm import LLM, Generation

DIM = 256


class FakeBackend:
    """Embeddings are hashed bags of words, so texts that share words are similar. Chat answers cite
    the first allowed ID and quote the start of its passage."""

    name = "fake"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reply: str | None = None

    def chat(self, model, messages, *, think, temperature, context, max_tokens=0) -> Generation:
        self.calls.append({"model": model, "messages": messages, "think": think, "max_tokens": max_tokens})
        prompt = messages[-1]["content"]
        if self.reply is not None:
            text = self.reply
        elif match := re.search(r"Cite with these IDs: ([A-Z]\d+)", prompt):
            first = match.group(1)
            passage = re.search(rf"\[{first}\][^\n]*\n([^\n]+)", prompt)
            text = f"{(passage.group(1) if passage else 'The sources agree')[:160].rstrip('.')} [{first}]."
        elif "JSON" in prompt:
            text = "{}"
        else:
            text = "A short summary of the conversation."
        return Generation(
            text=text,
            thinking="considered it" if think else "",
            model=model,
            prompt_tokens=len(prompt) // 4,
            output_tokens=len(text) // 4,
            context_window=context,
        )

    def embed(self, model, texts):
        out = []
        for text in texts:
            vector = [0.0] * DIM
            for word in terms(text):
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
            out.append(vector if any(vector) else [1.0] + [0.0] * (DIM - 1))
        return out

    def models(self):
        return ["fake-chat", "fake-embed"]

    def loaded(self):
        return []

    def unload(self, model):
        return None

    def pull(self, model, progress=None):
        return None


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def make_llm(fake_backend):
    def make(ws: Workspace) -> LLM:
        llm = LLM(ws.settings.models)
        llm.chat_backend = llm.embed_backend = fake_backend
        return llm

    return make


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    """A workspace with one document collection and one video-transcript collection."""
    settings = Settings()
    settings.assistant.name = "Test assistant"
    settings.assistant.owner = "Dr. Jane Smith"
    settings.models.chat, settings.models.embedding = "fake-chat", "fake-embed"
    write_config(tmp_path, settings=settings)
    docs = tmp_path / "data" / "documents"
    docs.mkdir(parents=True)
    (docs / "sleep.md").write_text(
        "# Sleep guide\n\n## Sleep duration\nAdults should sleep seven to nine hours per night for recovery "
        "and memory consolidation.\n\n## Caffeine\nCaffeine has a half-life of about five hours, so avoid "
        "coffee in the afternoon if sleep is poor.\n",
        encoding="utf-8",
    )
    videos = tmp_path / "data" / "videos"
    videos.mkdir()
    (videos / "lecture.txt").write_text(
        "Title: Lecture on hydration\nURL: https://www.youtube.com/watch?v=abc123\nPublished: 2026-03-01\n"
        "Speakers: Dr. Jane Smith\n---\n\n"
        "[00:00:05] Dr. Jane Smith: Today we talk about hydration and how much water athletes need.\n"
        "[00:01:10] Dr. Jane Smith: Drink about five to seven millilitres of water per kilogram before training.\n"
        "[00:02:30] Dr. Jane Smith: Thirst is a reasonable guide for most people during the day.\n",
        encoding="utf-8",
    )
    return Workspace(tmp_path)


@pytest.fixture
def indexed(workspace, make_llm):
    from citewise import index

    llm = make_llm(workspace)
    for collection in workspace.collections():
        index.build(workspace, collection, llm)
    return workspace, llm
