"""Transcripts: who said what, and when.

Accepted formats (one file per video or recording):

    Title: Lesson 3: Protein needs           <- optional header (Title, URL, Published, Speakers), then ---
    URL: https://www.youtube.com/watch?v=...
    ---
    ### Q&A 1                                <- optional block heading (a question-and-answer unit)
    [00:01:05] Jane Smith: Protein targets depend on...
    [00:01:40] Member 1: What about older adults?

Also: a timestamp on its own line followed by ``Speaker: text`` lines, caption-style ``[01:05] text``
lines without speakers, and SRT / WebVTT subtitle files.

Chunks never lose who said what: each line keeps its speaker. In a Q&A collection a unit is one
question with its whole answer (split only when long, repeating the question on every piece).
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from citewise.config import Collection
from citewise.ingest import Unit, text_hash, unit_id
from citewise.ingest.documents import clean, read_header, title_from_filename

QA_CHARS = 1400
TIME = r"(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?"
TIMESTAMP_ALONE = re.compile(rf"^\s*\[?({TIME})\]?\s*$")
TIMESTAMP_LINE = re.compile(rf"^\s*\[({TIME})\]\s*(.*)$|^\s*({TIME})\s+[-–—]?\s*(.+)$")
SPEAKER = re.compile(r"^([A-Z][\w .'\-]{0,40}?|Speaker \d+|SPEAKER_\d+): (.+)$")
CUE_TIME = re.compile(rf"^\s*({TIME})\s*-->\s*{TIME}")
NON_PEOPLE = ("Member", "Unknown", "Question", "Speaker ", "SPEAKER_", "Audience")


def looks_like_transcript(path: Path) -> bool:
    try:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[:400]
    except OSError:
        return False
    stamps = sum(1 for line in lines if TIMESTAMP_ALONE.match(line) or TIMESTAMP_LINE.match(line))
    return stamps >= 3 and stamps >= 0.2 * sum(1 for line in lines if line.strip())


def seconds(time: str) -> int:
    parts = [float(p.replace(",", ".")) for p in time.split(":")] if time else []
    total = 0.0
    for part in parts:
        total = total * 60 + part
    return int(total)


def hhmmss(value: float) -> str:
    value = int(value)
    return f"{value // 3600:02d}:{value % 3600 // 60:02d}:{value % 60:02d}"


def timestamped_url(url: str, time: str) -> str:
    """A link that opens the video at ``time``: YouTube ``t=``, Wistia/Kajabi ``wtime=``, else ``#t=``."""
    if not url or not time:
        return url
    at = seconds(time)
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if "youtube.com" in host or "youtu.be" in host:
        key = "t"
    elif "wistia" in host or "kajabi" in host or "mykajabi" in host:
        key = "wtime"
    else:
        return urlunsplit(parts._replace(fragment=f"t={at}"))
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != key] + [(key, f"{at}s")]
    return urlunsplit(parts._replace(query=urlencode(query)))


def parse(path: Path) -> tuple[dict[str, str], list[tuple[str, list[dict]]]]:
    """(header, blocks); a block is (heading, turns) and a turn is {time, speaker, text}."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    if path.suffix.lower() in {".srt", ".vtt"} or raw.lstrip().startswith("WEBVTT"):
        return {}, [("", _cues(raw))]
    lines = raw.splitlines()
    header, start = read_header(lines)
    blocks: list[tuple[str, list[dict]]] = [("", [])]
    time = ""
    for line in lines[start:]:
        if not line.strip():
            continue
        if line.startswith("### "):
            blocks.append((line[4:].strip(), []))
            continue
        alone = TIMESTAMP_ALONE.match(line)
        if alone:
            time = _norm(alone.group(1))
            continue
        stamped = TIMESTAMP_LINE.match(line)
        if stamped:
            time, line = _norm(stamped.group(1) or stamped.group(3)), (stamped.group(2) or stamped.group(4) or "")
        match = SPEAKER.match(line.strip())
        speaker, text = (match.group(1).strip(), match.group(2)) if match else ("", line)
        text = clean(text)
        if text:
            blocks[-1][1].append({"time": time, "speaker": speaker, "text": text})
    return header, [block for block in blocks if block[1]]


def _norm(time: str) -> str:
    return hhmmss(seconds(time))


def _cues(raw: str) -> list[dict]:
    turns: list[dict] = []
    time, text = "", []
    for line in raw.splitlines() + [""]:
        cue = CUE_TIME.match(line)
        if cue:
            time = _norm(cue.group(1))
        elif not line.strip():
            if text:
                body = clean(re.sub(r"<[^>]+>", "", " ".join(text)))
                match = SPEAKER.match(body)
                speaker, body = (match.group(1), match.group(2)) if match else ("", body)
                if body and not (turns and turns[-1]["text"].endswith(body)):  # rolling captions repeat
                    turns.append({"time": time, "speaker": speaker, "text": body})
            text = []
        elif not line.strip().isdigit() and not line.startswith(("WEBVTT", "NOTE", "Kind:", "Language:")):
            text.append(line.strip())
    return _merge_captions(turns)


def _merge_captions(turns: list[dict], window: int = 900) -> list[dict]:
    """Caption lines last a few seconds; merge same-speaker lines into ~1-minute turns."""
    merged: list[dict] = []
    for turn in turns:
        if merged and merged[-1]["speaker"] == turn["speaker"] and len(merged[-1]["text"]) < window:
            merged[-1]["text"] = f"{merged[-1]['text']} {turn['text']}"
        else:
            merged.append(dict(turn))
    return merged


def _pieces(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if current and len(current) + len(sentence) > size:
            pieces.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    return pieces + ([current] if current else [])


def chunk_turns(turns: list[dict], size: int, *, context: str = "") -> list[tuple[str, list[dict]]]:
    """Consecutive turns grouped into ~``size``-character chunks; long turns split at sentences, each
    piece keeping its speaker. ``context`` (the question) is repeated on every chunk after the first."""
    flat = [{**turn, "text": piece} for turn in turns for piece in _pieces(turn["text"], size)]
    chunks: list[tuple[str, list[dict]]] = []
    current: list[dict] = []
    length = 0
    for turn in flat:
        if current and length + len(turn["text"]) > size:
            chunks.append((current[0]["time"], current))
            current, length = [], 0
        current.append(turn)
        length += len(turn["text"]) + len(turn["speaker"]) + 2
    if current:
        chunks.append((current[0]["time"], current))
    if context and len(chunks) > 1:
        lead = {"time": "", "speaker": "Question (context)", "text": context[:300]}
        chunks = [chunks[0]] + [(time, [lead, *body]) for time, body in chunks[1:]]
    return chunks


def speakers_of(turns: list[dict]) -> tuple[str, list[str]]:
    """Main speaker (most words, named people before members) and everyone who spoke."""
    counts: dict[str, int] = {}
    for turn in turns:
        if turn["speaker"] and turn["speaker"] != "Question (context)":
            counts[turn["speaker"]] = counts.get(turn["speaker"], 0) + len(turn["text"])
    named = {k: v for k, v in counts.items() if not k.startswith(NON_PEOPLE)}
    pool = named or counts
    return (max(pool, key=pool.get) if pool else ""), list(counts)


def qa_blocks(turns: list[dict], hosts: set[str]) -> list[tuple[str, list[dict]]]:
    """Split a call into question-and-answer units: a new unit starts when someone other than a host
    speaks after a host has answered."""
    if not hosts:
        main, _ = speakers_of(turns)
        hosts = {main} if main else set()
    blocks: list[tuple[str, list[dict]]] = []
    answered = True
    for turn in turns:
        asker = bool(turn["speaker"]) and turn["speaker"] not in hosts
        if asker and answered:
            blocks.append((f"Q&A {len(blocks) + 1}", []))
            answered = False
        if not blocks:
            blocks.append(("", []))
        blocks[-1][1].append(turn)
        answered = answered or (turn["speaker"] in hosts and bool(blocks[-1][0]))
    return blocks


def transcript_units(path: Path, rel: str, collection: Collection, *, chunk_chars: int = 1000) -> list[Unit]:
    header, blocks = parse(path)
    title = header.get("title") or title_from_filename(path)
    url = header.get("url") or header.get("link") or ""
    published = (header.get("published") or header.get("date") or "")[:10]
    listed = [s.strip() for s in header.get("speakers", "").split(",") if s.strip()]
    default_speaker = (collection.speakers or listed)[0] if len(collection.speakers or listed) == 1 else ""
    is_qa = collection.role == "qa_transcript"
    for _, turns in blocks:
        for turn in turns:
            turn["speaker"] = turn["speaker"] or default_speaker
    hosts = set(collection.speakers) or {speakers_of([t for _, ts in blocks for t in ts])[0]} - {""}
    if is_qa and len(blocks) == 1 and not blocks[0][0]:
        blocks = qa_blocks(blocks[0][1], hosts)
    units: list[Unit] = []
    seen: set[str] = set()
    for heading, turns in blocks:
        if is_qa and heading.startswith("Q&A"):
            asker = next((t["text"] for t in turns if t["speaker"] not in hosts), turns[0]["text"])
            chunks = chunk_turns(turns, QA_CHARS, context=asker)
        else:
            chunks = chunk_turns(turns, chunk_chars)
        for time, body in chunks:
            main, speakers = speakers_of(body)
            lines = "\n".join(f"{t['speaker']}: {t['text']}" if t["speaker"] else t["text"] for t in body)
            where = " · ".join(part for part in (heading if heading.startswith("Q&A") else "", published) if part)
            text = f"{title}{f' ({where})' if where else ''}\n{lines}"
            digest = text_hash(text)
            if digest in seen or len(lines) < 80:
                continue
            seen.add(digest)
            units.append(
                Unit(
                    id=unit_id(collection.name, rel, time, digest[:16]),
                    collection=collection.name,
                    source=rel,
                    title=title,
                    text=text,
                    section=heading,
                    start=time,
                    speaker=main,
                    speakers=speakers,
                    url=url,
                    published=published,
                    kind="qa" if is_qa and heading.startswith("Q&A") else "transcript",
                )
            )
    return units


def write_transcript(
    path: Path,
    turns: list[dict],
    *,
    title: str,
    url: str = "",
    published: str = "",
    blocks: list[tuple[str, list[dict]]] | None = None,
) -> Path:
    """Write the canonical transcript format (header, ``---``, ``[hh:mm:ss] Speaker: text`` lines)."""
    speakers = sorted({t["speaker"] for t in turns if t.get("speaker") and not t["speaker"].startswith(NON_PEOPLE)})
    header = [f"Title: {title}"] + ([f"URL: {url}"] if url else []) + ([f"Published: {published}"] if published else [])
    header += [f"Speakers: {', '.join(speakers)}"] if speakers else []
    body: list[str] = []
    for heading, block in blocks or [("", turns)]:
        if heading:
            body += ["", f"### {heading}"]
        for turn in block:
            who = f"{turn['speaker']}: " if turn.get("speaker") else ""
            body.append(f"[{turn['time'] or '00:00:00'}] {who}{turn['text']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(header + ["---", ""] + body) + "\n", encoding="utf-8")
    return path
