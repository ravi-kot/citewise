from datetime import date

from citewise import index
from citewise.config import RetrievalConfig
from citewise.ingest import Unit
from citewise.rank import Evidence, assign_citations, rank, routes


def test_build_is_cached_and_detects_changes(workspace, make_llm, fake_backend):
    llm = make_llm(workspace)
    docs = workspace.collection("documents")
    first = index.build(workspace, docs, llm)
    assert first.units > 0 and not index.stale(workspace, docs)
    again = index.build(workspace, docs, llm)
    assert again.embedded == 0  # everything came from the cache
    (workspace.data_dir / "documents" / "new.txt").write_text(
        "Magnesium may help some people fall asleep a little faster at night. " * 2, encoding="utf-8"
    )
    assert index.stale(workspace, docs)
    assert index.build(workspace, docs, llm).units > first.units


def test_empty_collection_removes_its_index(workspace, make_llm):
    llm = make_llm(workspace)
    docs = workspace.collection("documents")
    index.build(workspace, docs, llm)
    for path in (workspace.data_dir / "documents").iterdir():
        path.unlink()
    index.build(workspace, docs, llm)
    assert index.load(workspace, "documents") is None


def test_hybrid_search_finds_the_right_passage(indexed):
    ws, llm = indexed
    idx = index.load(ws, "documents")
    question = "what is the half-life of caffeine"
    hits = idx.search(question, llm.embed_one(question), k=3)
    assert "half-life" in hits[0].unit.text
    assert idx.bm25("caffeine").max() > 0


def _evidence(text, role="primary", letter="S", score=0.6, published="", source="a.md"):
    unit = Unit(id=text[:10], collection=letter.lower(), source=source, title=source, text=text, published=published)
    return Evidence(unit, score, role, letter, letter)


def test_rank_drops_near_duplicates_caps_sources_and_applies_floors():
    cfg = RetrievalConfig()
    same = "protein intake for older adults should be higher than for young adults"
    candidates = [
        _evidence(same, source="a.md"),
        _evidence(same + " overall", source="b.md"),
        _evidence("protein distribution across meals matters for muscle", source="a.md"),
        _evidence("protein and kidney health in healthy people", source="a.md"),
        _evidence("weak match", role="reference", letter="R", score=0.35),
    ]
    ranked = rank("protein for older adults", candidates, cfg, today=date(2026, 12, 1))
    assert sum(e.unit.source == "a.md" for e in ranked) <= cfg.max_per_source
    assert not any(e.unit.source == "b.md" for e in ranked)  # near duplicate of a.md
    assert all(e.role != "reference" for e in ranked)  # below the reference floor


def test_citations_are_numbered_per_letter():
    cited = assign_citations([_evidence("a", letter="K"), _evidence("b"), _evidence("c", letter="V"), _evidence("d")])
    assert [e.cite for e in cited] == ["K1", "S1", "V1", "S2"]


def test_routes():
    assert "video" in routes("in which video does she explain this")
    assert "recent" in routes("what is the latest research")
    assert "owner" in routes("what does Jane think", owner="Dr. Jane Smith")
