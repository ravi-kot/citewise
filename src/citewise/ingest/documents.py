"""Documents: PDF (PyMuPDF), DOCX, HTML, Markdown and plain text, split into ~1000-character passages
that stay within one page and section. Running headers and footers, page numbers, reference lists
and garbled text are dropped."""

from __future__ import annotations

import re
import unicodedata
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from citewise.config import Collection
from citewise.ingest import Unit, unit_id

REFERENCE_HEADINGS = {
    "references",
    "bibliography",
    "literature cited",
    "works cited",
    "reference list",
    "cited literature",
}
COMMON_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "methods",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "summary",
}
_BIB_VOLUME_PAGES = re.compile(r"\b(?:19|20)\d{2}\s*[;.,]\s*\d+\s*(?:\(\d+\))?\s*[:,]\s*[A-Za-z]?\d+")
_BIB_AUTHORS = re.compile(r"^\s*\[?\d+[\].)]?\s+[A-Z][A-Za-z'’-]+,?\s+[A-Z]{1,3}[,.]")
_PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.IGNORECASE)
_HEADER_KEYS = {"title", "url", "link", "published", "date", "author", "speakers", "source"}
_PUNCT = str.maketrans(
    {
        "\u00a0": " ",
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2212": "-",
    }
)


def clean(text: str) -> str:
    """Normalise whitespace, ligatures and dashes; keeps every language's letters."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text.translate(_PUNCT))).strip()


def title_from_filename(path: Path) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_]+", " ", path.stem)).strip() or path.name


def read_header(lines: list[str]) -> tuple[dict[str, str], int]:
    """``Key: value`` metadata at the top of a text file (or ``---`` front matter); returns (fields, body start)."""
    fields: dict[str, str] = {}
    start = 0
    fenced = bool(lines) and lines[0].strip() == "---"
    for index, line in enumerate(lines[1:] if fenced else lines, start=1 if fenced else 0):
        stripped = line.strip()
        if stripped == "---":
            return fields, index + 1
        key, sep, value = stripped.partition(":")
        if sep and key.strip().lower() in _HEADER_KEYS and (value.strip() or fenced):
            fields[key.strip().lower()] = value.strip().strip('"')
            start = index + 1
            continue
        if not stripped and fields:
            continue
        break
    if fenced and not fields:
        return {}, 0
    return fields, start


def document_units(path: Path, rel: str, collection: Collection, *, chunk_chars: int = 1000) -> list[Unit]:
    suffix = path.suffix.lower()
    meta: dict[str, str] = {}
    if suffix == ".pdf":
        title, blocks = _pdf_blocks(path)
    elif suffix == ".docx":
        title, blocks = _docx_blocks(path)
    elif suffix in {".html", ".htm"}:
        title, blocks = _html_blocks(path)
    else:
        lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        meta, start = read_header(lines)
        title, blocks = _text_blocks(lines[start:], markdown=suffix in {".md", ".markdown"})
    title = meta.get("title") or title or title_from_filename(path)
    units: list[Unit] = []
    seen: set[str] = set()
    for page, section, text in _group(blocks, chunk_chars):
        if text in seen:
            continue
        seen.add(text)
        units.append(
            Unit(
                id=unit_id(collection.name, rel, page, len(units), text[:64]),
                collection=collection.name,
                source=rel,
                title=title,
                text=text,
                page=page,
                section=section,
                url=meta.get("url") or meta.get("link") or "",
                published=(meta.get("published") or meta.get("date") or "")[:10],
            )
        )
    return units


# ---------------------------------------------------------------------------------------------- PDF
def _pdf_blocks(path: Path) -> tuple[str, list[tuple[int, str, str]]]:
    import pymupdf

    blocks: list[tuple[int, str, str]] = []
    section, in_references = "", False
    with pymupdf.open(str(path)) as document:
        meta_title = clean((document.metadata or {}).get("title") or "")
        pages = [page.get_text("blocks", sort=True) for page in document]
    boilerplate = _repeated_lines(pages)
    for number, page_blocks in enumerate(pages, start=1):
        for block in page_blocks:
            lines = [ln for ln in _lines(block[4] if len(block) > 4 else "") if _line_key(ln) not in boilerplate]
            if not lines or (len(lines) == 1 and _PAGE_NUMBER.match(lines[0])):
                continue
            heading = _heading(lines)
            if heading:
                section = heading
                in_references = heading.lower() in REFERENCE_HEADINGS  # reference lists end at the next heading
                lines = lines[1:]
            text = clean(" ".join(lines))
            if not text or in_references or _is_bibliography(text) or _is_garbled(text):
                continue
            blocks.append((number, section, text))
    title = (
        meta_title
        if 8 <= len(meta_title) <= 200 and not meta_title.lower().startswith(("microsoft", "untitled"))
        else ""
    )
    return title, blocks


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _line_key(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.lower())).strip()


def _repeated_lines(pages: list[list]) -> set[str]:
    """Running headers and footers: short lines repeated on many pages."""
    counts: dict[str, int] = {}
    for blocks in pages:
        for key in {_line_key(ln) for b in blocks for ln in _lines(b[4] if len(b) > 4 else "") if len(ln) <= 100}:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(3, len(pages) // 5)
    return {key for key, count in counts.items() if count >= threshold and key.strip("# ")}


def _heading(lines: list[str]) -> str:
    first = clean(lines[0])
    if re.fullmatch(r"(?:\w ){3,}\w", first):
        first = first.replace(" ", "")  # "R E F E R E N C E S"
    lowered = first.lower().rstrip(":")
    if lowered in COMMON_HEADINGS | REFERENCE_HEADINGS:
        return first.rstrip(":").title()
    short = len(first) <= 90 and not first.endswith(".") and sum(c.isalpha() for c in first) >= 6 and len(lines) <= 2
    if short and (re.match(r"^\d+(\.\d+)*\s+\w", first) or first.isupper()):
        return first
    return ""


def _is_bibliography(text: str) -> bool:
    hits = len(_BIB_VOLUME_PAGES.findall(text))
    return hits >= 2 or (hits >= 1 and bool(_BIB_AUTHORS.match(text)))


def _is_garbled(text: str) -> bool:
    """Fonts with custom encodings come out as control characters."""
    return sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\t\r") > 2


# --------------------------------------------------------------------------------------- DOCX, HTML
def _docx_blocks(path: Path) -> tuple[str, list[tuple[int, str, str]]]:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
        core = (
            archive.read("docProps/core.xml").decode("utf-8", "replace")
            if "docProps/core.xml" in archive.namelist()
            else ""
        )
    blocks: list[tuple[int, str, str]] = []
    section = ""
    for paragraph in root.iter(f"{{{ns['w']}}}p"):
        text = clean("".join(node.text or "" for node in paragraph.iter(f"{{{ns['w']}}}t")))
        if not text:
            continue
        style = paragraph.find("w:pPr/w:pStyle", ns)
        if style is not None and re.match(r"(Heading|Title)", style.get(f"{{{ns['w']}}}val", "")):
            section = text
            continue
        blocks.append((0, section, text))
    match = re.search(r"<dc:title>([^<]+)</dc:title>", core)
    return (clean(match.group(1)) if match else ""), blocks


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form"}
    BLOCK = {"p", "div", "li", "br", "tr", "section", "article", "blockquote", "pre", "td"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title, self.blocks, self.section = "", [], ""
        self._skip = 0
        self._tag = ""
        self._buffer: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self.SKIP:
            self._skip += 1
        if tag in self.BLOCK or re.fullmatch(r"h[1-6]", tag):
            self._flush()
        self._tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if re.fullmatch(r"h[1-6]", tag):
            self.section = clean(" ".join(self._buffer)) or self.section
            self._buffer = []
        elif tag in self.BLOCK:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._tag == "title" and not self.title:
            self.title = clean(data)
        elif not self._skip and data.strip() and self._tag != "title":
            self._buffer.append(data)

    def _flush(self) -> None:
        text = clean(" ".join(self._buffer))
        if text:
            self.blocks.append((0, self.section, text))
        self._buffer = []


def _html_blocks(path: Path) -> tuple[str, list[tuple[int, str, str]]]:
    parser = _HTMLText()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    parser._flush()
    return parser.title, parser.blocks


def _text_blocks(lines: list[str], *, markdown: bool) -> tuple[str, list[tuple[int, str, str]]]:
    blocks: list[tuple[int, str, str]] = []
    title, section, paragraph = "", "", []

    def flush() -> None:
        text = clean(" ".join(paragraph))
        if text:
            blocks.append((0, section, text))
        paragraph.clear()

    for line in lines:
        heading = re.match(r"^(#{1,6})\s+(.*)$", line) if markdown else None
        if heading:
            flush()
            section = clean(heading.group(2).strip("# "))
            if heading.group(1) == "#" and not title:
                title = section
            continue
        if line.strip():
            paragraph.append(line.strip())
        else:
            flush()
    flush()
    return title, blocks


# ------------------------------------------------------------------------------------------ chunking
def _split(text: str, size: int) -> list[str]:
    if len(text) <= size:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        while len(sentence) > size:  # a run-on "sentence" (tables, lists) is cut at a word boundary
            cut = sentence.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            pieces.append((current + " " + sentence[:cut]).strip() if current else sentence[:cut])
            current, sentence = "", sentence[cut:].strip()
        if current and len(current) + len(sentence) + 1 > size:
            pieces.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _group(blocks: list[tuple[int, str, str]], size: int) -> list[tuple[int, str, str]]:
    """Merge consecutive blocks on the same page and section up to ``size`` characters."""
    out: list[tuple[int, str, str]] = []
    for page, section, text in blocks:
        for piece in _split(text, size):
            if out and out[-1][0] == page and out[-1][1] == section and len(out[-1][2]) + len(piece) + 1 <= size:
                out[-1] = (page, section, f"{out[-1][2]} {piece}")
            else:
                out.append((page, section, piece))
    return [(page, section, text) for page, section, text in out if len(text) >= 40]
