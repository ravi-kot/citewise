from citewise.answer import (
    NO_EVIDENCE,
    UNCITED_NOTE,
    Assistant,
    attach_citations,
    clean_citations,
    normalize_citations,
    source_card,
)
from citewise.ingest import Unit
from citewise.knowledge import Knowledge, extract_json, read_period
from citewise.rank import Evidence


def _ev(cite, text="Caffeine has a half-life of about five hours in healthy adults"):
    unit = Unit(id=cite, collection="documents", source="documents/sleep.md", title="Sleep guide", text=text)
    return Evidence(unit, 0.7, "primary", cite[0], "Documents", cite=cite)


def test_citation_normalising_and_cleaning():
    evidence = [_ev("S1"), _ev("S2")]
    assert normalize_citations("x [S1, S2] y [S1, 2]") == "x [S1][S2] y [S1][S2]"
    text = clean_citations("One (S1). Two [S9] [S]. Three [S2] [S2].\n[S1] [S2]", evidence)
    assert text == "One [S1]. Two. Three [S2]."


def test_attach_citations_only_for_clear_restatements():
    evidence = [_ev("S1")]
    text, added = attach_citations(
        "Caffeine has a half-life of about five hours. The weather is nice today and warm.", evidence
    )
    assert added == 1 and text.startswith("Caffeine has a half-life of about five hours [S1].")
    assert "warm." in text and "warm [S1]" not in text


def test_answer_cites_and_lists_sources(indexed, make_llm):
    ws, llm = indexed
    answer = Assistant(ws, llm).answer("How many hours should adults sleep per night?")
    assert answer.supported
    assert answer.cited and answer.cited[0].unit.source == "documents/sleep.md"
    card = source_card(answer.cited[0])
    assert card["title"] and card["collection"] == "Documents"


def test_video_answers_link_to_the_moment(indexed):
    ws, llm = indexed
    ws.settings.retrieval.min_score = 0.0  # fake embeddings score long transcripts low; this test is about links
    evidence = Assistant(ws, llm).retrieve("How much water per kilogram before training in the lecture video?")
    video = [e for e in evidence if e.role == "transcript"]
    assert video and "t=" in source_card(video[0])["url"]


def test_unrelated_question_is_refused(indexed):
    ws, llm = indexed
    answer = Assistant(ws, llm).answer("Who won the football world cup in 1966?")
    assert not answer.supported and answer.text == NO_EVIDENCE


def test_uncited_answers_get_a_note(indexed, fake_backend):
    ws, llm = indexed
    fake_backend.reply = "Sleep matters."
    answer = Assistant(ws, llm).answer("How many hours should adults sleep per night?")
    assert UNCITED_NOTE in answer.text


def test_thinking_budget_falls_back_to_a_direct_answer(indexed, fake_backend):
    ws, llm = indexed
    original = fake_backend.chat

    def looping(model, messages, *, think, temperature, context, max_tokens=0):
        if think:
            from citewise.llm import Generation

            return Generation(
                text="",
                thinking="wait, let me check again " * 50,
                model=model,
                output_tokens=max_tokens,
                truncated=True,
            )
        return original(model, messages, think=think, temperature=temperature, context=context, max_tokens=max_tokens)

    fake_backend.chat = looping
    answer = Assistant(ws, llm).answer("How many hours should adults sleep per night?", think=True)
    assert answer.supported and answer.cited
    assert answer.trace.get("truncated") is True


def test_saved_knowledge_is_cited_first(indexed):
    ws, llm = indexed
    store = Knowledge(ws.state_dir / "knowledge.sqlite")
    proposal = store.propose("Adults over 65 should sleep seven to eight hours per night.", llm)
    store.save(proposal, llm)
    answer = Assistant(ws, llm).answer("How many hours should adults over 65 sleep per night?")
    assert answer.evidence[0].cite == "K1"


def test_knowledge_replace_supersedes(tmp_path, workspace, make_llm):
    llm = make_llm(workspace)
    store = Knowledge(tmp_path / "k.sqlite")
    first = store.save(store.propose("Take creatine at three grams per day.", llm), llm)
    proposal = store.propose("Correction: take creatine at five grams per day instead.", llm)
    assert proposal["related"]["id"] == first["id"] and proposal["relation"] == "contradicts"
    store.save(proposal, llm, replace=True)
    active = store.items()
    assert len(active) == 1 and "five grams" in active[0]["text"]


def test_month_phrases_need_context(indexed):
    from datetime import date

    ws, llm = indexed
    today = date(2026, 12, 25)
    start, end, _ = read_period("what did I save in March", llm, today)
    assert (start, end) == ("2026-03-01", "2026-03-31")
    assert read_period("you may want to check protein", llm, today)[0] is None


def test_extract_json():
    import pytest

    assert extract_json('Here: {"kind": "fact"} done') == {"kind": "fact"}
    with pytest.raises(ValueError):
        extract_json("no json")
