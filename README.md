# citewise

**A local assistant that answers from your own documents, videos and notes, and cites every claim.**

citewise reads your PDFs, Word files, web pages, Markdown, subtitles, YouTube videos and recordings. It
answers questions about them in a web app, in the terminal, or through an OpenAI-compatible API. Every
answer links to the exact page or the exact moment in a video. It runs on your own machine: by default
with [Ollama](https://ollama.com) and the smallest current Qwen model (`qwen3.5:0.8b`), or with a
[vLLM](https://github.com/vllm-project/vllm) or [SGLang](https://github.com/sgl-project/sglang) server.

- **Cited answers:** `[S1]` for documents, `[V2]` for videos (with "Watch at 00:12:31"), and `[K1]` for knowledge you saved.
- **Separate collections:** one folder per collection, each with its own index, letter and weight, ranked together.
- **Videos:** paste a YouTube video, playlist or channel link. Captions are used, so no GPU is needed.
  Other recordings are transcribed locally, with speaker names.
- **Saved knowledge:** correct the assistant in plain words. You review each change before it is saved,
  and conflicts with earlier notes are shown.
- **Fits the machine:** `citewise init` detects the GPU, VRAM and RAM and picks the models and settings for them.

## Quick start

You need Python 3.10 or newer. These three commands are all it takes:

```bash
pip install citewise                 # or: uv tool install citewise
citewise init my-kb --demo           # detects hardware, installs Ollama and the models (asks first)
cd my-kb && citewise serve           # opens http://127.0.0.1:8484
```

`--demo` adds a short guide so you can ask a question at once. Add your own material next:

```bash
citewise add ~/papers/ report.docx https://www.youtube.com/watch?v=VIDEO_ID
```

You can also copy files into `my-kb/data/<folder>/`, or use **Library** in the web app.

<details>
<summary>Install from source</summary>

```bash
git clone https://github.com/ravi-kot/citewise.git && cd citewise
uv sync                              # or: python -m venv .venv && .venv/bin/pip install -e .
uv run citewise init my-kb --demo
```
</details>

## Hardware

`citewise init` always starts with the smallest model, because it is fast and works everywhere.
`citewise doctor` tells you when the machine can run a larger one. Larger models give noticeably
better answers.

| Machine | Backend | Chat model | Switch with |
|---|---|---|---|
| Laptop, CPU only, 8 GB RAM | Ollama | `qwen3.5:0.8b` (default) | — |
| GPU with 4–6 GB VRAM | Ollama | `qwen3.5:2b` | `citewise models use qwen3.5:2b` |
| GPU with 6–10 GB VRAM | Ollama | `qwen3.5:4b` | `citewise models use qwen3.5:4b` |
| GPU with 10 GB+ VRAM | Ollama | `qwen3.5:9b` | `citewise models use qwen3.5:9b` |
| Linux server, many users | vLLM or SGLang | `Qwen/Qwen3.5-0.8B` or larger | `citewise init --backend vllm` |

Embeddings always use `qwen3-embedding:0.6b`, about 1 GB. **Think** (step-by-step reasoning) uses the same
chat model, so it needs no extra memory.

To use vLLM or SGLang, start the server first, then point citewise at it:

```bash
vllm serve Qwen/Qwen3.5-0.8B --port 8000      # or: python -m sglang.launch_server --model-path Qwen/Qwen3.5-0.8B --port 8000
citewise init my-kb --backend vllm --base-url http://127.0.0.1:8000/v1
```

## Your data

A workspace is a folder:

```
my-kb/
  citewise.toml          settings (commented; every line is optional)
  data/
    documents/           one folder per collection: PDF, DOCX, HTML, MD, TXT, SRT, VTT, audio, video
    videos/
    coaching_calls/
  .citewise/             indexes, chats, saved knowledge, jobs (created for you; keep it out of git)
```

Each folder under `data/` is a **collection**. Its role is guessed from the name; for example, `videos`
becomes `transcript` and `calls` or `q_and_a` becomes `qa_transcript`. You can set it explicitly with an
optional `collection.toml`:

```toml
title = "Lab lectures"
letter = "L"             # citation letter, e.g. [L3]
role = "transcript"      # primary | transcript | qa_transcript | guest | reference | external
weight = 0.05            # added to the ranking score (roles already have sensible weights)
speakers = ["Dr. Jane Smith"]   # who speaks in recordings that have no speaker labels
note = "Recorded 2024-2026"
```

| Role | Use it for | How it is treated |
|---|---|---|
| `primary` | the owner's own writing | ranked first |
| `transcript` | the owner's lectures and videos | ranked high; answers link to the moment |
| `qa_transcript` | calls or Q&A with members | each question is kept with its answer; members are anonymised |
| `guest` | talks by other experts | attributed to the guest, never to the owner |
| `reference` | textbooks and background material | used when nothing closer exists |
| `external` | papers and other people's material | cited as outside evidence |

Set `[assistant] owner` in `citewise.toml` to whose views the primary material holds, for example
`owner = "Dr. Jane Smith"`. Answers then say who holds a view.

### Videos and recordings

- **YouTube:** `citewise add <link>` works for a video, a playlist or a channel. The captions are used.
  Add `--watch` to pick up new uploads every 6 hours while `citewise serve` runs.
- **Video pages you are logged in to** (for example, a course platform): set
  `[jobs] cookies_from_browser = "chrome"`. citewise only reads; it never posts.
- **Recordings without captions, or local audio and video files:** install the media extra.

```bash
pip install "citewise[media]"        # faster-whisper, pyannote, spaCy (several GB, includes PyTorch)
hf auth login                        # once, after accepting the terms of pyannote/speaker-diarization-community-1
citewise voices add "Dr. Jane Smith" sample.mp3    # optional: names this speaker in new transcripts
```

Transcription runs in a background queue. When the GPU is busy, the `[jobs] policy` setting decides:

- `auto` (default): free GPU memory from idle models, or fall back to the CPU.
- `"nightly 03:00"`: wait for a quiet hour.
- `never`: do not transcribe.

Emails and phone numbers are always removed from transcripts. In `qa_transcript` collections, member names
are replaced with "Member A", "Member B", and so on.

## Commands

| Command | What it does |
|---|---|
| `citewise init [DIR]` | create a workspace for this machine (`--demo`, `--backend`, `--model`, `--yes`, `--no-pull`) |
| `citewise doctor` | check Python, hardware, backend, models, indexes and port; prints a fix for each problem |
| `citewise add SOURCE...` | add files, folders or links (`--to FOLDER`, `--speakers "A, B"`, `--watch`) and index them |
| `citewise index [FOLDER...]` | update indexes after you change files (`--force` rebuilds everything) |
| `citewise ask "question"` | answer in the terminal with sources (`--think`, `--json`) |
| `citewise serve` | web app and API (`--port`, `--host 0.0.0.0` to share; an access token is then required) |
| `citewise status` | collections, passages and saved knowledge (`--json`) |
| `citewise models [list\|pull\|use NAME]` | see which models fit, download them, or switch the chat model |
| `citewise jobs` | indexing and transcription jobs (`--run` runs queued jobs now) |
| `citewise voices add NAME FILE` | add a reference voice for naming speakers |

Every command accepts `-w DIR` to work on a workspace other than the current one. Every setting can be
overridden with an environment variable, `CITEWISE_<SECTION>_<KEY>`, for example
`CITEWISE_MODELS_CHAT=qwen3.5:4b citewise serve`.

## API

`citewise serve` also serves an OpenAI-compatible endpoint, so any OpenAI client or chat UI can use your
library:

```bash
curl http://127.0.0.1:8484/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "citewise", "messages": [{"role": "user", "content": "What does the guide say about videos?"}]}'
```

The reply is a standard chat completion with one extra field, `citations`: a list of the sources cited,
each with its title, page or timestamp, link and quote. With `--host 0.0.0.0`, send the token as
`Authorization: Bearer <token>`. `citewise serve --show-token` prints it.

## FAQ

**Which questions does it refuse?** It refuses when nothing in your library is close enough to the question.
An answer that cites nothing (for example, arithmetic) gets a visible note.

**Answers are slow the first time.** The first question loads the model into memory, which can take up to a
minute on CPU. Later questions take seconds; models stay loaded for 30 minutes (`[models] keep_alive`).

**Answers are vague or get details wrong.** The default 0.8B model is small. If `citewise doctor` says the
machine can run a larger one, switch with `citewise models use qwen3.5:4b`.

**I changed or deleted files.** Run `citewise index`, or click rebuild in the Library. `citewise serve` also
updates changed folders when it starts.

**How do I share it on my network?** Run `citewise serve --host 0.0.0.0`. An access token is created and
printed. Put it behind HTTPS (for example Caddy or nginx) before exposing it to the internet.

**Where is my data?** Everything stays in the workspace folder. Delete `.citewise/` to start the indexes and
chats from scratch; your files in `data/` are never changed.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Tests use a fake model, so they need no GPU, Ollama or network access.

## License

[Apache-2.0](LICENSE)
