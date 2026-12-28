# citewise: instructions for AI agents

This file is for an AI agent or chatbot that installs, runs or operates citewise for a user. Humans
should read [README.md](README.md). Follow the steps in order, and check each one before moving on.

## Goal

Within about 10 minutes, the user should have a working citewise **workspace**: a folder holding their
documents and videos. They can ask questions about it in a web app at `http://127.0.0.1:8484`, and every
answer cites its sources.

## Facts

- **Package and command:** `citewise`. Python 3.10 or newer. Works on Linux, macOS and Windows.
- **Default models (Ollama):** chat `qwen3.5:0.8b`, embeddings `qwen3-embedding:0.6b`. About 2 GB to download.
- **Other backend:** any OpenAI-compatible server (vLLM, SGLang, llama.cpp, LM Studio), with `--backend openai --base-url URL`.
- **Workspace:** `citewise.toml`, then `data/<collection>/` for the user's files, then `.citewise/` for
  generated state (safe to delete, never commit).
- **Exit codes:**
  - `citewise doctor` exits 0 when every required check passes, and 1 when one fails.
  - `citewise ask` exits 0 for a cited answer, 2 when the library has no evidence, and 1 on error.
- **Machine-readable output:** `--json` on `doctor`, `status`, `ask` and `jobs`.

## Steps

### 1. Install

Use the first of these that is available:

```bash
uv tool install git+https://github.com/ravi-kot/citewise.git          # if `uv` exists (preferred: isolated, puts `citewise` on PATH)
pipx install git+https://github.com/ravi-kot/citewise.git             # if `pipx` exists
python -m pip install git+https://github.com/ravi-kot/citewise.git    # otherwise; use a virtual environment if the system Python is managed
```

From a clone instead: `git clone https://github.com/ravi-kot/citewise.git`, `cd citewise`, `uv sync`, then prefix every command with `uv run`.

**Check:** `citewise --version` prints `citewise 0.1.0` or later.

### 2. Create the workspace

Ask the user where the workspace should live, what to call the assistant, and (optionally) whose views
the main documents hold. If they don't say, use `./citewise-kb` and leave out `--name` and `--owner`.

```bash
citewise init ./citewise-kb --demo --yes --name "Lab assistant" --owner "Dr. Jane Smith"
```

- **Without `--yes`:** `init` asks before installing Ollama or downloading models. Use `--yes` only when the
  user has agreed to those steps, or has asked you to set everything up.
- **The models download (~2 GB) takes minutes.** Let the command finish; do not interrupt it.
- **`--demo`** adds one guide document so step 4 can be checked straight away.
- **`Only N GB of free disk`:** tell the user. Models and indexes need a few GB; ask before downloading, or
  pick a folder on a larger disk.
- **If Ollama could not be installed automatically:** tell the user to install it from
  https://ollama.com/download, then run `citewise models pull` in the workspace.

**Check:** the output includes a `Next:` block and the file `./citewise-kb/citewise.toml` exists.

### 3. Verify

```bash
cd ./citewise-kb
citewise doctor
```

The remaining steps run inside the workspace. If your shell does not keep the working directory between
commands, add `-w ./citewise-kb` to every `citewise` command.

**Check:** it ends with `All required checks passed.` and exits 0. If not, apply the `fix:` printed under
each `FAIL` line, then run it again. Lines marked `warn` and `info` are optional; tell the user about them.
A `documents … not indexed yet` warning is expected here; step 4 fixes it.

### 4. Index and ask

```bash
citewise index
citewise ask "What does citewise do?"
```

**Check:** the answer contains a citation such as `[S1]` and ends with a `Sources:` list. The first answer
can take up to a minute on CPU, because the model is loading.

### 5. Add the user's material

```bash
citewise add /path/to/file-or-folder --to documents
citewise add "https://www.youtube.com/watch?v=VIDEO_ID" --to videos
```

- **Grouping:** put material by different people, or of different kinds, in different folders (`--to NAME`).
  The folder name sets the role (see "Decision rules" below).
- **Speaker names:** add `--speakers "Full Name"` when the recordings have one main speaker and no speaker labels.
- **Watching a channel:** add `--watch` to a channel or playlist link to keep checking it for new videos.
- `add` indexes what it added; no separate `citewise index` is needed. Use `citewise index` after copying
  files into `data/` by hand.

**Check:** `citewise status` lists each folder with `up to date` and a non-zero passage count.

### 6. Start the app

```bash
citewise serve --no-browser          # agents; a person in a terminal can leave out --no-browser
```

Run it in the background or in a separate terminal: it keeps running until it is stopped (Ctrl+C, or stop
the process you started, and only that one). The app is at `http://127.0.0.1:8484`, or at the port you
passed with `--port`.

**Check:** `curl -s http://127.0.0.1:8484/api/health` (with your port) returns `{"status":"ok",...}`.

## Decision rules

| Situation | Do this |
|---|---|
| `citewise doctor` reports `model size: … can run qwen3.5:2b, qwen3.5:4b` | Offer the user the largest model listed (`qwen3.5:2b` is the middle option): `citewise models use qwen3.5:4b`. It is slower but more accurate. Do not switch without asking. |
| Linux server with a large GPU, several users at once | Use vLLM or SGLang. Start it with `vllm serve Qwen/Qwen3.5-4B --port 8000`, then run `citewise init DIR --backend vllm --base-url http://127.0.0.1:8000/v1`. |
| Ollama is already installed and used by other apps | Keep it. citewise only adds models. Never change the existing Ollama settings or services. |
| Port 8484 is in use | `citewise serve --port 8100` (any free port). |
| The user wants access from other machines | `citewise serve --host 0.0.0.0`. An access token is printed; give it to the user. Recommend HTTPS (Caddy or nginx) before exposing it to the internet. |
| YouTube links | No extra install. Captions are used. |
| Local audio or video files, or pages without captions | `pip install "citewise[media] @ git+https://github.com/ravi-kot/citewise.git"` (several GB). For speaker labels, the user must accept the terms of `pyannote/speaker-diarization-community-1` on Hugging Face and run `hf auth login` themselves. |
| Video pages behind a login (course platforms) | Set `cookies_from_browser = "chrome"` (or the user's browser) under `[jobs]` in `citewise.toml`. citewise only reads pages. |
| The owner's own writing | A folder such as `data/documents/` (role `primary`). |
| The owner's lectures or videos | `data/videos/` (role `transcript`). |
| Calls or Q&A with members | `data/calls/` (role `qa_transcript`; members are anonymised). |
| Talks by other experts | `data/guest_talks/` (role `guest`). |
| Textbooks | `data/reference/` (role `reference`). |
| Papers by others | `data/papers/` (role `external`). |
| The answers should hold one person's views | Set `owner = "Full Name"` under `[assistant]` in `citewise.toml`. |

To set a role explicitly, write `data/<folder>/collection.toml` with `role = "..."` (see README).

## Never do this

- Commit or upload `.citewise/`. It holds chats, saved knowledge and the access token.
- Run `citewise serve --host 0.0.0.0` without giving the user the token, or turn the token off.
- Type tokens or passwords for the user, such as Hugging Face or browser logins. The user enters these themselves.
- Change, restart or reconfigure an Ollama installation the user already had, beyond pulling the citewise models.
- Delete files in `data/`. To remove a document, use the Library in the web app: it moves the file to
  `.citewise/trash/` and rebuilds the index.
- Pull models larger than the defaults without asking. They can take tens of GB of disk space.

## Fixes

| Symptom | Fix |
|---|---|
| `citewise: command not found` | Open a new shell, or run `python -m citewise`. With `uv tool`, run `uv tool update-shell`. |
| `no citewise.toml here or above` | `cd` into the workspace, or pass `-w DIR`, or set `CITEWISE_HOME=DIR`. |
| `backend … not reachable` | Start Ollama (the desktop app, or `ollama serve`), or start the vLLM/SGLang server. |
| `chat model … FAIL` | `citewise models pull` |
| `indexed with <other model>` | `citewise index --force` (after the embedding model changed) |
| `ask` exits 2: "I could not find this in your sources" | The library has nothing on that question. Add material, or rephrase the question. |
| The first answer times out on a slow CPU | Raise `timeout` under `[models]` (in seconds), or use a GPU. |
| `Transcription needs the media extra` | `pip install "citewise[media] @ git+https://github.com/ravi-kot/citewise.git"` |
| Transcripts have no speaker labels | Hugging Face access to pyannote is missing: the user accepts the terms and runs `hf auth login`. |
| YouTube asks to "confirm you're not a bot" | Set `cookies_from_browser` under `[jobs]`. Do not try to get around it in other ways. |

## Using citewise from another program

`citewise serve` exposes an OpenAI-compatible API at `http://127.0.0.1:8484/v1` (`POST /v1/chat/completions`,
`GET /v1/models`), with the model name `citewise`. The reply has a `citations` list next to `choices`:

```bash
curl -s http://127.0.0.1:8484/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "citewise", "messages": [{"role": "user", "content": "What does citewise do?"}]}'
```
 For one-off questions in scripts, run
`citewise ask "…" --json`. It returns `answer`, `supported`, `sources` and `trace`.
