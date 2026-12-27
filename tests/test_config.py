from pathlib import Path

import pytest

from citewise import hardware
from citewise.config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    Settings,
    Workspace,
    guess_role,
    load_settings,
    write_config,
)


def test_defaults_are_the_smallest_qwen_models():
    assert DEFAULT_CHAT_MODEL == "qwen3.5:0.8b"
    assert DEFAULT_EMBEDDING_MODEL == "qwen3-embedding:0.6b"
    assert Settings().models.chat == DEFAULT_CHAT_MODEL


def test_written_config_round_trips(tmp_path: Path):
    settings = Settings()
    settings.assistant.name = 'Lab "assistant"'
    settings.server.port = 9001
    write_config(tmp_path, settings=settings)
    loaded = load_settings(tmp_path)
    assert loaded.assistant.name == 'Lab "assistant"'
    assert loaded.server.port == 9001


def test_environment_overrides(tmp_path: Path, monkeypatch):
    write_config(tmp_path, settings=Settings())
    monkeypatch.setenv("CITEWISE_MODELS_CHAT", "qwen3.5:4b")
    monkeypatch.setenv("CITEWISE_SERVER_PORT", "9100")
    monkeypatch.setenv("CITEWISE_LIVE_SEARCH_PROVIDER", "pubmed")
    settings = load_settings(tmp_path)
    assert (settings.models.chat, settings.server.port, settings.live_search.provider) == ("qwen3.5:4b", 9100, "pubmed")


def test_find_walks_up_and_reports_missing(tmp_path: Path):
    write_config(tmp_path, settings=Settings())
    nested = tmp_path / "data" / "x"
    nested.mkdir(parents=True)
    assert Workspace.find(nested).root == tmp_path
    with pytest.raises(FileNotFoundError):
        Workspace.find(tmp_path.parent / "nowhere-citewise")


def test_collections_get_roles_and_unique_letters(tmp_path: Path):
    write_config(tmp_path, settings=Settings())
    for name in ("papers", "videos", "coaching_calls", "guest_talks", "reference_books", "slides"):
        (tmp_path / "data" / name).mkdir(parents=True)
    (tmp_path / "data" / "slides" / "collection.toml").write_text(
        'title = "Slides"\nletter = "S"\nrole = "primary"\n', encoding="utf-8"
    )
    ws = Workspace(tmp_path)
    collections = {c.name: c for c in ws.collections()}
    assert collections["videos"].role == "transcript"
    assert collections["coaching_calls"].role == "qa_transcript"
    assert collections["guest_talks"].role == "guest"
    assert collections["reference_books"].role == "reference"
    letters = [c.letter for c in collections.values()]
    assert len(letters) == len(set(letters))
    assert not {"K", "W"} & set(letters)


def test_guess_role_defaults_to_primary(tmp_path: Path):
    assert guess_role(tmp_path / "my notes") == "primary"


def test_recommend_always_defaults_to_smallest_model():
    cpu = hardware.Hardware(os="linux", arch="x86_64", cpus=4, ram_gb=8, disk_free_gb=50, gpus=[])
    big = hardware.Hardware(
        os="linux",
        arch="x86_64",
        cpus=32,
        ram_gb=64,
        disk_free_gb=500,
        gpus=[hardware.GPU(name="A100", vendor="nvidia", memory_gb=80, free_gb=80)],
    )
    assert hardware.recommend(cpu).chat_model == "qwen3.5:0.8b"
    assert hardware.recommend(big).chat_model == "qwen3.5:0.8b"
    assert "qwen3.5:9b" in hardware.recommend(big).larger_models
    assert hardware.recommend(cpu).whisper_model != "large-v3"


def test_detect_runs_anywhere():
    hw = hardware.detect()
    assert hw.cpus >= 1
    assert isinstance(hw.to_dict(), dict)
