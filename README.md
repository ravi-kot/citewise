# citewise

**Ask questions about your own documents and videos. Get answers with sources, from an AI that runs on your own machine.**

## The problem

Most people have knowledge locked up in files: papers, reports, lectures, meeting recordings, notes. AI
assistants are good at answering questions about that kind of material, but using one usually means
accepting three problems:

1. **Your data leaves your hands.** The strongest models run in someone else's cloud. To ask about a
   document, you upload it. For patient notes, unpublished research, client files or student records, that
   is often not allowed, and sometimes it is simply not a risk you want to take.
2. **You can't check the answer.** A chatbot can sound certain and be wrong. If it doesn't show where an
   answer came from, you have to find out yourself.
3. **Doing it privately is hard work.** Open models can run on your own hardware, but you still have to pick
   one that fits, serve it, read the files, build a search index, write the prompts, check the citations and
   put an interface on top. That is weeks of work before the first useful answer.

## What citewise does

citewise is that whole system in one package. You point it at a folder, and it gives you a private
assistant that knows what is in it.

**Your data stays with you.** Your files, the search index, the AI model and your chats all live on your
machine. There is no account and no cloud service, and citewise collects no usage data. Once it is set up,
it can answer questions with the network unplugged.

**Modern AI on the hardware you already have.** Open models have become small enough to run on edge devices:
a laptop, a workstation, a server in your lab. citewise looks at your machine, picks a model that fits and
sets it up. It starts with the smallest current Qwen model and tells you when your machine can run a better one.

**Every answer shows its source.** Answers link to the page of the document or the moment in the video they
came from, so you can check them in seconds. When nothing in your library is close to the question, citewise
says so instead of guessing.

> **What to expect.** A small model on a laptop is not as capable as the largest cloud models. citewise makes
> up for part of that by finding the right passages first, so the model reads the answer instead of having to
> remember it. It can still get details wrong, which is why the sources are always there to check.

## Quick start

You need Python 3.10 or newer.

```bash
pip install git+https://github.com/ravi-kot/citewise.git
citewise init my-kb --demo           # checks your hardware; asks before installing Ollama or a model
cd my-kb
citewise serve                       # opens http://127.0.0.1:8484
```

`--demo` adds a short guide, so you can ask a question right away. Then add your own material:

```bash
citewise add report.docx papers/ https://www.youtube.com/watch?v=VIDEO_ID
```

You can also copy files into `my-kb/data/<folder>/`, or use **Library** in the web app. If something doesn't
work, `citewise doctor` finds the problem and prints the fix.

**Using an AI assistant to set this up?** Give it [INSTRUCTIONS.md](INSTRUCTIONS.md). It has every step, with
a check after each one.

<details>
<summary>Install from source</summary>

```bash
git clone https://github.com/ravi-kot/citewise.git
cd citewise
uv sync                              # or create a virtual environment and run: pip install -e .
uv run citewise init my-kb --demo
```
</details>

## For developers

You don't have to build the retrieval pipeline. Run `citewise serve` and call it like any OpenAI-compatible
model. If your app already uses the OpenAI client, you change the address:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8484/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="citewise",
    messages=[{"role": "user", "content": "How do I add a YouTube video?"}],
)
print(reply.choices[0].message.content)  # the answer, with markers such as [S1]
print(reply.citations)  # each source: title, page or timestamp, link, quote
```

- **Any material:** PDF, Word, HTML, Markdown, text, subtitles, YouTube links, audio and video. A new
  project is a new folder, not new code.
- **One settings file:** `citewise.toml`. Every setting has a default, so you can start with none.
- **Scriptable:** `ask`, `status`, `doctor` and `jobs` accept `--json`.
- **Room to grow:** move from a laptop to a [vLLM](https://github.com/vllm-project/vllm) or
  [SGLang](https://github.com/sgl-project/sglang) server by changing settings. Your app stays the same.

With `--host 0.0.0.0`, pass the access token as `api_key`. `citewise serve --show-token` prints it.

## How it works

1. **Read.** Files are split into passages. Videos use their captions, or are transcribed on your machine.
2. **Index.** Each folder gets its own search index, by meaning and by keyword.
3. **Find.** A question searches every folder. The best passages are ranked together, and your main
   material wins close calls against reference books and other people's work.
4. **Answer.** The model is told to answer from those passages only and to mark each source: `[S1]` for a
   document, `[V2]` for a video.
5. **Correct.** If something is wrong, say so in plain words. You review the correction before it is saved,
   and later answers use it, marked `[K1]`.

## What leaves your machine

Your questions, files and answers don't, with the default settings. citewise uses the network only for:

| When | What is contacted |
|---|---|
| Setup | the Ollama and Hugging Face download servers, to fetch the models |
| You add a link | the site you linked to, such as YouTube |
| You turn on live search (off by default) | PubMed, which receives keywords from the question |
| You set a model server on another machine | that server, which receives your questions and the passages found |

The web app is reachable only from your own computer unless you choose to share it, and sharing requires an
access token. Indexes and chats are ordinary files that citewise does not encrypt, so use disk encryption if
the material is sensitive.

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
# faster-whisper, pyannote, spaCy (several GB, includes PyTorch)
pip install "citewise[media] @ git+https://github.com/ravi-kot/citewise.git"
hf auth login        # once, after accepting the terms of pyannote/speaker-diarization-community-1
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
