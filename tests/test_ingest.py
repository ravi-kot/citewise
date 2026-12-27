import zipfile
from pathlib import Path

import pymupdf

from citewise.config import Collection
from citewise.ingest import parse_file, supported
from citewise.ingest.documents import clean, read_header
from citewise.ingest.transcripts import hhmmss, looks_like_transcript, seconds, timestamped_url

DOCS = Collection(name="documents", title="Documents", letter="S", role="primary")
CALLS = Collection(name="calls", title="Calls", letter="C", role="qa_transcript", speakers=["Dr. Jane Smith"])
BODY = "Protein needs rise with age because muscle becomes less responsive to amino acids at each meal. " * 3


def test_markdown_keeps_sections_and_front_matter(tmp_path: Path):
    path = tmp_path / "guide.md"
    path.write_text(
        f"---\ntitle: Ageing guide\nurl: https://example.org/guide\n---\n# Intro\n\n## Protein\n{BODY}\n",
        encoding="utf-8",
    )
    units = parse_file(path, "documents/guide.md", DOCS)
    assert units and units[0].title == "Ageing guide"
    assert units[0].section == "Protein"
    assert units[0].url == "https://example.org/guide"


def test_pdf_pages_and_unicode(tmp_path: Path):
    path = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    for n in range(2):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), f"Page {n + 1} text. " + BODY)
    doc.save(path)
    units = parse_file(path, "documents/paper.pdf", DOCS)
    assert {u.page for u in units} == {1, 2}
    assert clean("Café – naïve “quotes”") == 'Café - naïve "quotes"'


def test_docx_and_html(tmp_path: Path):
    docx = tmp_path / "notes.docx"
    xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        f"<w:p><w:r><w:t>{BODY}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", xml)
    html = tmp_path / "page.html"
    html.write_text(
        f"<html><head><title>Web page</title><script>var x=1;</script></head><body><h2>Protein</h2><p>{BODY}</p></body></html>",
        encoding="utf-8",
    )
    assert "amino acids" in parse_file(docx, "documents/notes.docx", DOCS)[0].text
    page = parse_file(html, "documents/page.html", DOCS)
    assert page[0].title == "Web page" and "var x" not in page[0].text


def test_header_reader():
    header, start = read_header(["Title: A talk", "Speakers: A, B", "---", "body"])
    assert header == {"title": "A talk", "speakers": "A, B"} and start == 3


def test_transcript_keeps_speakers_times_and_links(workspace):
    collection = workspace.collection("videos")
    path = workspace.data_dir / "videos" / "lecture.txt"
    assert looks_like_transcript(path)
    units = parse_file(path, "videos/lecture.txt", collection)
    assert units[0].kind == "transcript"
    assert units[0].start == "00:00:05"
    assert units[0].speaker == "Dr. Jane Smith"
    assert units[0].published == "2026-03-01"


def test_srt_captions_are_merged(tmp_path: Path):
    path = tmp_path / "talk.srt"
    cues = "".join(
        f"{i}\n00:00:{i * 2:02d},000 --> 00:00:{i * 2 + 2:02d},000\nline number {i} about protein timing\n\n"
        for i in range(1, 8)
    )
    path.write_text(cues, encoding="utf-8")
    units = parse_file(
        path, "videos/talk.srt", Collection(name="videos", title="Videos", letter="V", role="transcript")
    )
    assert len(units) == 1 and units[0].start == "00:00:02"
    assert "line number 7" in units[0].text


def test_qa_calls_pair_member_questions_with_host_answers(tmp_path: Path):
    path = tmp_path / "call.txt"
    path.write_text(
        "Title: Group call\n---\n"
        "[00:00:01] Dr. Jane Smith: Welcome everyone to the call today.\n"
        "[00:01:00] Member A: How much protein should I eat at breakfast if I train in the morning?\n"
        "[00:01:30] Dr. Jane Smith: Aim for roughly thirty to forty grams at breakfast and spread the rest evenly.\n"
        "[00:03:00] Member B: Is creatine safe to take every day for years?\n"
        "[00:03:20] Dr. Jane Smith: Yes, three to five grams a day is well studied and safe for healthy adults.\n",
        encoding="utf-8",
    )
    units = parse_file(path, "calls/call.txt", CALLS)
    qa = [u for u in units if u.kind == "qa"]
    assert len(qa) == 2
    assert "Member A" in qa[0].text and "thirty to forty grams" in qa[0].text
    assert qa[0].speaker == "Dr. Jane Smith"


def test_time_helpers():
    assert seconds("01:02:03") == 3723 and seconds("02:03") == 123
    assert hhmmss(3723.4) == "01:02:03"
    assert timestamped_url("https://www.youtube.com/watch?v=x", "00:01:05") == "https://www.youtube.com/watch?v=x&t=65s"
    assert "wtime=65" in timestamped_url("https://fast.wistia.net/embed/iframe/abc", "00:01:05")
    assert timestamped_url("https://example.org/v.mp4", "00:01:05").endswith("#t=65")


def test_supported_files(tmp_path: Path):
    assert supported(tmp_path / "a.pdf") and supported(tmp_path / "b.vtt")
    assert not supported(tmp_path / "collection.toml") and not supported(tmp_path / ".hidden.md")
