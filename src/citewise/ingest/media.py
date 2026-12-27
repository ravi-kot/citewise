"""Links and media files become transcripts in a collection folder.

* YouTube (videos, playlists, channels): the captions are downloaded, so no GPU is needed.
* Other pages yt-dlp supports (Vimeo, Wistia embeds, Kajabi and other course pages): captions when there
  are some, otherwise the audio is downloaded and transcribed. For pages behind a login, set
  ``[jobs] cookies_from_browser = "chrome"`` (read-only: it only downloads).
* Audio and video files: transcribed locally (``citewise[media]``).

Every transcript is a ``.txt`` file in ``data/<collection>/`` with the title, link and date in its header,
so a citation opens the video at the quoted moment. ``.citewise/media.json`` remembers which links are
done; ``.citewise/watch.json`` lists channels and playlists checked for new videos.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from citewise.config import MEDIA_SUFFIXES, Collection, Workspace
from citewise.ingest.transcripts import hhmmss, write_transcript

URL = re.compile(r"^https?://", re.I)
CAPTION_LANGS = ("en", "en-US", "en-GB", "en-orig")


def is_url(value: str) -> bool:
    return bool(URL.match(value.strip()))


def safe_name(title: str, limit: int = 90) -> str:
    return re.sub(r"\s+", " ", re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title)).strip(" .")[:limit] or "untitled"


class Registry:
    """``url -> transcript file`` for links already ingested, and watched channels/playlists."""

    def __init__(self, ws: Workspace) -> None:
        self.path = ws.state_dir / "media.json"
        self.watch_path = ws.state_dir / "watch.json"
        self.done: dict[str, str] = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.watched: list[dict[str, str]] = (
            json.loads(self.watch_path.read_text(encoding="utf-8")) if self.watch_path.exists() else []
        )

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.done, indent=1), encoding="utf-8")
        self.watch_path.write_text(json.dumps(self.watched, indent=1), encoding="utf-8")

    def watch(self, url: str, collection: str) -> None:
        if not any(w["url"] == url for w in self.watched):
            self.watched.append(
                {"url": url, "collection": collection, "added": datetime.now(timezone.utc).date().isoformat()}
            )
            self.save()


def _ydl(ws: Workspace, **options: Any):
    import yt_dlp

    base: dict[str, Any] = {"quiet": True, "no_warnings": True, "noprogress": True}
    browser = ws.settings.jobs.cookies_from_browser
    if browser:
        base["cookiesfrombrowser"] = (browser,)
    return yt_dlp.YoutubeDL({**base, **options})


def expand(ws: Workspace, url: str) -> list[str]:
    """Video URLs for a link: itself, or every entry of a playlist or channel."""
    with _ydl(ws, extract_flat="in_playlist", skip_download=True) as ydl:
        info = ydl.extract_info(url, download=False)
    if info.get("_type") in {"playlist", "multi_video"}:
        out = []
        for entry in info.get("entries") or []:
            if entry and entry.get("_type") in {"playlist", "multi_video"} and entry.get("url"):
                out += expand(ws, entry["url"])  # a channel's tabs (videos, shorts, live)
            elif entry:
                out.append(entry.get("webpage_url") or entry.get("url") or "")
        return [u for u in out if u]
    return [info.get("webpage_url") or url]


def _captions(ydl, info: dict[str, Any]) -> list[dict] | None:
    """Turns from the video's captions (manual first, then automatic), or None when it has none."""
    language = (info.get("language") or "en").split("-")[0]
    for source in (info.get("subtitles") or {}, info.get("automatic_captions") or {}):
        langs = [lang for lang in (*CAPTION_LANGS, language) if lang in source] or [
            lang for lang in source if lang.startswith(language)
        ]
        for lang in langs:
            tracks = {t.get("ext"): t for t in source[lang]}
            track = tracks.get("json3") or tracks.get("vtt")
            if not track:
                continue
            raw = ydl.urlopen(track["url"]).read().decode("utf-8", errors="replace")
            turns = _json3(raw) if track.get("ext") == "json3" else None
            if turns is None:
                from citewise.ingest.transcripts import _cues

                turns = _cues(raw)
            if turns:
                return turns
    return None


def _json3(raw: str) -> list[dict] | None:
    try:
        events = json.loads(raw).get("events", [])
    except ValueError:
        return None
    turns: list[dict] = []
    for event in events:
        text = "".join(seg.get("utf8", "") for seg in event.get("segs") or []).replace("\n", " ").strip()
        if not text:
            continue
        start = hhmmss(event.get("tStartMs", 0) / 1000)
        if turns and len(turns[-1]["text"]) < 900:
            turns[-1]["text"] += " " + text
        else:
            turns.append({"time": start, "speaker": "", "text": text})
    return turns


def ingest_url(
    ws: Workspace,
    url: str,
    collection: Collection,
    *,
    transcribe_audio: Callable[[Path, dict[str, Any]], list[dict]] | None,
    speakers: list[str] | None = None,
    say: Callable[[str], None] = lambda _m: None,
) -> list[Path]:
    """Transcripts for one link (a video, playlist or channel). Already-ingested videos are skipped."""
    registry = Registry(ws)
    written: list[Path] = []
    videos = expand(ws, url)
    for n, video in enumerate(videos, start=1):
        if video in registry.done and (ws.data_dir / registry.done[video]).exists():
            continue
        say(f"{n}/{len(videos)}: reading {video}")
        with _ydl(ws, skip_download=True) as ydl:
            info = ydl.extract_info(video, download=False)
            turns = _captions(ydl, info)
        title = info.get("title") or video
        published = _date(info.get("upload_date") or info.get("release_date"))
        if turns is None:
            if transcribe_audio is None:
                raise RuntimeError(
                    f'{title}: no captions, and transcription is not installed (pip install "citewise[media]").'
                )
            audio = _download_audio(ws, video, say)
            try:
                turns = transcribe_audio(audio, {"speakers": speakers or []})
            finally:
                audio.unlink(missing_ok=True)
        elif speakers and len(speakers) == 1:
            for turn in turns:
                turn["speaker"] = speakers[0]
        target = ws.data_dir / collection.name / f"{safe_name(title)} [{info.get('id', n)}].txt"
        write_transcript(target, turns, title=title, url=info.get("webpage_url") or video, published=published)
        registry.done[video] = target.relative_to(ws.data_dir).as_posix()
        registry.save()
        written.append(target)
    return written


def ingest_file(
    ws: Workspace,
    path: Path,
    collection: Collection,
    *,
    transcribe_audio: Callable[[Path, dict[str, Any]], list[dict]],
    speakers: list[str] | None = None,
    title: str = "",
    url: str = "",
) -> Path:
    turns = transcribe_audio(path, {"speakers": speakers or []})
    target = ws.data_dir / collection.name / f"{safe_name(title or path.stem)}.txt"
    published = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).date().isoformat()
    return write_transcript(target, turns, title=title or path.stem, url=url, published=published)


def untranscribed(ws: Workspace, collection: Collection) -> list[Path]:
    """Audio/video files dropped into a collection folder that have no transcript beside them yet."""
    folder = ws.data_dir / collection.name
    if not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.rglob("*")
        if p.suffix.lower() in MEDIA_SUFFIXES and not p.with_suffix(".txt").exists() and ".trash" not in p.parts
    )


def _download_audio(ws: Workspace, url: str, say: Callable[[str], None]) -> Path:
    folder = ws.state_dir / "media"
    folder.mkdir(parents=True, exist_ok=True)
    say("downloading audio")
    with _ydl(ws, format="bestaudio/best", outtmpl=str(folder / "%(id)s.%(ext)s")) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info))


def _date(value: str | None) -> str:
    if value and re.fullmatch(r"\d{8}", value):
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return ""
