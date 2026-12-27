"""Speech to text with speakers, on the local GPU (or CPU): ``pip install "citewise[media]"``.

faster-whisper gives words with timestamps; pyannote separates speakers and gives one voice embedding
per speaker. A speaker is named only when their voice matches a saved reference voice
(``citewise voices add "Name" sample.mp3``) or, when names were given for a recording, when they are
clearly its main unnamed speaker. Everyone else is "Unknown speaker" or, in Q&A collections,
"Member A/B/...": per recording, never linked across recordings. Emails, phone numbers and handles are
always removed; in Q&A collections, people's names are too (except known speakers).

Diarization uses the gated model pyannote/speaker-diarization-community-1: accept its terms on Hugging
Face and run ``hf auth login`` once. Without it, transcripts have no speaker labels.
"""

from __future__ import annotations

import gc
import json
import os
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np

from citewise.config import Collection, JobsConfig

MATCH = 0.55  # cosine needed to name a speaker from a reference voice
SAME_VOICE = 0.6  # the same person in two pieces of one recording
PIECE_SECONDS = 20 * 60  # diarize long recordings in pieces (memory)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE = re.compile(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b")
HANDLE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}")
FILLER = re.compile(
    r"^(?:(?:yeah|yes|yep|okay|ok|right|mm+|uh+|um+|hmm+|wow|cool|nice|great|thank you|thanks)[.,!?]?\s*)+$", re.I
)
WHISPER_GHOSTS = re.compile(
    r"\b(?:thanks? (?:you )?for watching[.!]?|please subscribe[^.]*[.!]?|subtitles? by [^.]*\.?|transcribed by [^.]*\.?|"
    r"(?:www\.)?\w+\.(?:com|org) (?:community)?)\s*$",
    re.I,
)

# pyannote reports usage (recording length, speaker count) to its makers unless told not to.
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")

_models: dict = {}


def available() -> bool:
    try:
        import av  # noqa: F401
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def require() -> None:
    if not available():
        raise RuntimeError('Transcription needs the media extra: pip install "citewise[media]"')


def audio_of(path: Path) -> np.ndarray:
    """16 kHz mono float32 audio from any audio or video file (PyAV; no ffmpeg install needed)."""
    import av

    chunks = []
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(frame)]
        chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _whisper(cfg: JobsConfig, device: str):
    key = (cfg.whisper_model, device)
    if _models.get("asr_key") != key:
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        model = WhisperModel(
            cfg.whisper_model, device=device, compute_type="int8_float16" if device == "cuda" else "int8"
        )
        _models.update(asr_key=key, asr=BatchedInferencePipeline(model=model))
    return _models["asr"]


def _diarizer(cfg: JobsConfig, device: str):
    if "diar" not in _models:
        try:
            import torch
            from pyannote.audio import Pipeline

            try:
                pipeline = Pipeline.from_pretrained(cfg.diarization_model)
            except TypeError:
                pipeline = Pipeline.from_pretrained(cfg.diarization_model, use_auth_token=None)
            _models["diar"] = pipeline.to(torch.device(device)) if pipeline is not None else None
        except Exception:  # noqa: BLE001 - not installed or not authorised: no speaker labels
            _models["diar"] = None
    return _models["diar"]


def release() -> None:
    """Free GPU memory after a job so the chat model gets it back."""
    _models.clear()
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def words_of(audio: np.ndarray, cfg: JobsConfig, device: str, *, prompt: str = "") -> list[tuple[float, float, str]]:
    pieces, _ = _whisper(cfg, device).transcribe(
        audio, batch_size=8 if device == "cuda" else 2, word_timestamps=True, initial_prompt=prompt or None
    )
    return [(w.start, w.end, w.word) for piece in pieces for w in (piece.words or [])]


def diarize(
    audio: np.ndarray, cfg: JobsConfig, device: str
) -> tuple[list[tuple[float, float, str]], dict[str, np.ndarray]]:
    """Speaker turns plus one voice embedding per speaker, linked across 20-minute pieces by voice."""
    pipeline = _diarizer(cfg, device)
    if pipeline is None:
        return [], {}
    import torch

    step = PIECE_SECONDS * 16000
    turns: list[tuple[float, float, str]] = []
    voices: dict[str, list[np.ndarray]] = {}
    for offset in range(0, len(audio), step):
        output = pipeline({"waveform": torch.from_numpy(audio[offset : offset + step])[None], "sample_rate": 16000})
        annotation = getattr(output, "speaker_diarization", output)
        embeddings = getattr(output, "speaker_embeddings", None)
        piece = [(t.start, t.end, label) for t, _, label in annotation.itertracks(yield_label=True)]
        centroids = (
            {label: np.asarray(embeddings[i], dtype=np.float32) for i, label in enumerate(annotation.labels())}
            if embeddings is not None
            else {}
        )
        mapping: dict[str, str] = {}
        for label in annotation.labels():
            vector = _unit(centroids[label]) if label in centroids else None
            scores = (
                {g: float(_unit(np.mean(v, axis=0)) @ vector) for g, v in voices.items() if v}
                if vector is not None
                else {}
            )
            best = max(scores.items(), key=lambda item: item[1]) if scores else (None, 0.0)
            if best[0] and best[1] >= SAME_VOICE and best[0] not in mapping.values():
                mapping[label] = best[0]
            else:
                mapping[label] = f"SPEAKER_{len(voices):02d}"
                voices[mapping[label]] = []
            if vector is not None:
                voices[mapping[label]].append(vector)
        seconds = offset / 16000
        turns += [(s + seconds, e + seconds, mapping[label]) for s, e, label in piece]
    return turns, {g: np.mean(v, axis=0) for g, v in voices.items() if v}


def talk_time(turns: list[tuple[float, float, str]]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for start, end, label in turns:
        totals[label] = totals.get(label, 0.0) + end - start
    return totals


def load_voices(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    return {name: np.asarray(v, dtype=np.float32) for name, v in json.loads(path.read_text(encoding="utf-8")).items()}


def name_speakers(turns, centroids, voices: dict[str, np.ndarray], *, given: list[str], qa: bool) -> dict[str, str]:
    totals = talk_time(turns)
    order = sorted(totals, key=lambda label: -totals[label])
    names: dict[str, str] = {}
    for label in order:
        scores = {n: float(_unit(centroids[label]) @ _unit(v)) for n, v in voices.items()} if label in centroids else {}
        best = max(scores.items(), key=lambda item: item[1]) if scores else (None, 0.0)
        names[label] = best[0] if best[0] and best[1] >= MATCH and best[0] not in names.values() else ""
    remaining = [n for n in given if n not in names.values()]
    total = sum(totals.values()) or 1.0
    for label in order:  # names given for this recording go to its main unnamed speakers, if they talk enough
        if remaining and not names[label] and totals[label] > 0.2 * total:
            names[label] = remaining.pop(0)
    members = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for label in order:
        if not names[label]:
            names[label] = f"Member {next(members, 'Z')}" if qa else "Unknown speaker"
    return names


def attribute(words, turns, names: dict[str, str], default: str) -> list[dict]:
    """Each word goes to the speaker whose turn overlaps it most; words merge into speaker turns."""
    segments: list[dict] = []
    for start, end, word in words:
        best, overlap = default, 0.0
        for t_start, t_end, label in turns:
            if t_end < start or t_start > end:
                continue
            shared = min(t_end, end) - max(t_start, start)
            if shared > overlap:
                best, overlap = names.get(label, default), shared
        if segments and segments[-1]["speaker"] == best and start - segments[-1]["end"] < 1.5:
            segments[-1]["text"] += word
            segments[-1]["end"] = end
        else:
            segments.append({"start": start, "end": end, "speaker": best, "text": word})
    return segments


def tidy(segments: list[dict], *, known: set[str], redact_names: bool) -> list[dict]:
    """Drop filler and Whisper's phantom phrases, collapse loops, merge same-speaker turns, redact."""
    redactor = _Redactor(known) if redact_names else None
    merged: list[dict] = []
    for segment in segments:
        text = re.sub(r"\b([\w']+(?:\s+[\w']+){0,3}[.,!?]?)(?:\s+\1){2,}", r"\1", segment["text"].strip(), flags=re.I)
        text = WHISPER_GHOSTS.sub("", text).strip()
        if not text or FILLER.match(text):
            continue
        scrap = segment["speaker"] in {"Unknown speaker", ""} and len(text.split()) <= 3
        if (
            merged
            and (scrap or merged[-1]["speaker"] == segment["speaker"])
            and segment["start"] - merged[-1]["end"] < 4
        ):
            merged[-1]["text"] += " " + text
            merged[-1]["end"] = segment["end"]
        else:
            merged.append({**segment, "text": text})
    for turn in merged:
        turn["text"] = EMAIL.sub("[email]", PHONE.sub("[phone]", HANDLE.sub("[handle]", turn["text"])))
        if redactor is not None:
            turn["text"] = redactor(turn["text"])
    return merged


class _Redactor:
    """Replace people's names with [name] (spaCy), except speakers and names you keep."""

    def __init__(self, known: set[str]) -> None:
        self.keep = {part for name in known for part in name.split()}
        try:
            import spacy

            self.nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
        except Exception:  # noqa: BLE001 - model not installed: python -m spacy download en_core_web_sm
            self.nlp = None

    def __call__(self, text: str) -> str:
        if self.nlp is None:
            return text
        out, last = [], 0
        for ent in self.nlp(text).ents:
            parts = re.findall(r"[A-Za-z][A-Za-z'-]+", ent.text)
            if (
                ent.label_ != "PERSON"
                or not parts
                or all(p in self.keep for p in parts)
                or any(p.isupper() for p in parts)
            ):
                continue
            out.append(text[last : ent.start_char] + "[name]")
            last = ent.end_char
        return "".join(out) + text[last:]


def transcribe(
    path: Path,
    collection: Collection,
    cfg: JobsConfig,
    *,
    device: str,
    voices_path: Path,
    speakers: list[str] | None = None,
    keep_names: set[str] | None = None,
    say: Callable[[str], None] = lambda _m: None,
) -> list[dict]:
    """Turns ``{time, speaker, text}`` for one audio or video file."""
    require()
    from citewise.ingest.transcripts import hhmmss

    given = list(speakers or [])
    known = set(collection.speakers) | set(given) | set(keep_names or set())
    audio = audio_of(path)
    say(f"transcribing {len(audio) / 16000 / 60:.0f} min of audio ({cfg.whisper_model} on {device})")
    hint = f"{collection.title}. Speakers: {', '.join(sorted(known))}." if known else ""
    words = words_of(audio, cfg, device, prompt=hint)
    say("separating speakers")
    turns, centroids = diarize(audio, cfg, device)
    voices = load_voices(voices_path)
    qa = collection.role == "qa_transcript"
    single = (collection.speakers + given)[0] if len(set(collection.speakers + given)) == 1 else ""
    names = name_speakers(turns, centroids, voices, given=given or collection.speakers, qa=qa) if turns else {}
    segments = attribute(words, turns, names, default=single or ("" if not turns else "Unknown speaker"))
    merged = tidy(segments, known=known | set(voices), redact_names=qa)
    release()
    return [{"time": hhmmss(t["start"]), "speaker": t["speaker"], "text": t["text"]} for t in merged]


def add_voice(name: str, sample: Path, voices_path: Path, cfg: JobsConfig, device: str) -> float:
    """Save a reference voice from a recording where ``name`` is the main speaker. Returns their talk seconds."""
    require()
    audio = audio_of(sample)
    turns, centroids = diarize(audio, cfg, device)
    release()
    if not centroids:
        raise RuntimeError(
            "Speaker separation is unavailable: accept the pyannote model terms on Hugging Face and run `hf auth login`."
        )
    totals = talk_time(turns)
    main = max(totals, key=totals.get)
    voices = json.loads(voices_path.read_text(encoding="utf-8")) if voices_path.exists() else {}
    voices[name] = _unit(centroids[main]).tolist()
    voices_path.parent.mkdir(parents=True, exist_ok=True)
    voices_path.write_text(json.dumps(voices), encoding="utf-8")
    return totals[main]
