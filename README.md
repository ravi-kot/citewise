# CiteWise

**An AI assistant built around your knowledge, not just a language model.**

CiteWise is an open-source framework for turning locally hosted language models into personal and domain-specific AI assistants. Give it your documents, research, notes, and recordings, and launch a web application that can reason over your knowledge, cite its sources, and incorporate the information you teach it.

**New here?** [Try it in four commands](#quick-start) · [Find what you need](#find-what-you-need) · [See what it can do](#what-citewise-makes-possible) · [Call it from your app](#use-citewise-in-your-own-application)

## Is this for you?

**Use CiteWise to build:**

- a **personal assistant** over your own notes, documents, and recordings;
- a **research assistant** that answers from your papers and shows the page it used;
- a **team assistant** for internal documentation and procedures;
- a **teaching assistant** grounded in your lectures and textbooks;
- a **knowledge backend** for an app that already speaks the OpenAI API.

**Look elsewhere if you need** an agent that takes actions for you, separate accounts and permissions for each user, or a fine-tuned model.

## Why we built CiteWise

Running powerful language models is becoming easier. Building useful applications around them is still unnecessarily difficult.

Open-weight models give developers the opportunity to build AI systems on infrastructure they control. Inference engines such as [Ollama](https://ollama.com), [vLLM](https://github.com/vllm-project/vllm), and [SGLang](https://github.com/sgl-project/sglang) have made local and self-hosted inference increasingly practical. Yet the moment a developer wants to build an assistant around their own expertise, the problem becomes much larger than serving a model.

Where does its knowledge come from? How does it distinguish a relevant source from an irrelevant one? How does it remember a correction made yesterday? How do conversations remain usable within a limited context window? And how do you make all of this accessible to someone who is not an AI engineer?

These are fundamental requirements of a knowledge assistant, not problems every developer should have to solve independently.

While autonomous agents receive much of the attention in AI development, a significant class of problems calls for a different approach. Researchers need to explore their findings. Engineers need to navigate technical knowledge. Educators need assistants grounded in their own teaching material. Organizations need to make their accumulated expertise accessible without routinely sending it to an external service.

They do not necessarily need an agent that acts on their behalf. They need an assistant that understands the information they work with.

CiteWise was created to make building that assistant straightforward.

It provides the layer between model serving and the end user: knowledge ingestion, retrieval, citation management, persistent knowledge, conversation memory, and an application interface. The same assistant can start on a laptop and connect to a larger inference server as its requirements grow.

**Choose the model. Define the knowledge. Control the application.**

## Quick start

You need Python 3.10 or newer and about 2 GB of disk space for the default models. A GPU helps but is not required.

```bash
pip install git+https://github.com/ravi-kot/citewise.git
citewise init my-kb --demo --name "My Assistant"
cd my-kb
citewise serve
```

Your assistant is available at **http://127.0.0.1:8484**. Ask it *"How do I add a YouTube video?"* and you get an answer with its source:

```text
To add a YouTube video, run `citewise add` followed by the link to the video [S1].

Sources:
  [S1] citewise quick guide (Documents)
```

`[S1]` marks the passage the answer came from. In the web app, open the source to read it.

CiteWise detects your hardware, prepares a model configuration, and offers to install Ollama or download models when needed. The demo workspace includes a guide so you can try the assistant immediately.

Add your own knowledge using the web interface or command line:

```bash
citewise add report.pdf notes/ --to documents
citewise add "https://www.youtube.com/watch?v=VIDEO_ID" --to videos
citewise ask "What does the report say about response times?"
```

If something does not work, run `citewise doctor`. It checks your setup and prints a fix for each problem.

## Find what you need

| I want to... | Do this |
| --- | --- |
| Ask questions about my files | `citewise add <files or folders>`, then ask in the web app or with `citewise ask` |
| Search videos and lectures | `citewise add <YouTube link>`; for recordings without captions, see [Audio and video](#audio-and-video) |
| Correct something it got wrong | Type `Update knowledge: ...` in a chat and approve the change |
| Get better answers | `citewise doctor` shows the larger models your machine can run; see [Configure your models](#configure-your-models) |
| Keep my work separate from other people's | Use one folder per source; see [Structure your knowledge](#structure-your-knowledge) |
| Use it from my own code | Point any OpenAI client at `http://127.0.0.1:8484/v1`; see [the example](#use-citewise-in-your-own-application) |
| Use my own vLLM or SGLang server | See [Use vLLM, SGLang, or another model server](#use-vllm-sglang-or-another-model-server) |
| Share it on my network | `citewise serve --host 0.0.0.0`; read [Data control and deployment](#data-control-and-deployment) first |
| Let an AI coding agent install it | Give the agent [INSTRUCTIONS.md](INSTRUCTIONS.md) |

## What CiteWise makes possible

### Give an assistant knowledge it was never trained on

Connect your own documents, notes, lectures, research papers, and recordings to the model through retrieval-augmented generation (RAG). Each collection is indexed independently, allowing material from different people, organizations, and domains to remain distinguishable.

CiteWise combines semantic vector search with BM25 keyword search using reciprocal rank fusion. A global ranking stage accounts for relevance, source roles, speakers, and available publication information. Deduplication and diversity-aware selection keep repeated material from overwhelming the evidence.

Responses are grounded in retrieved passages and link to source documents, pages, transcript excerpts, or video timestamps where available. When the available material does not adequately support an answer, CiteWise can explain that the information is missing rather than inventing a source. Citations help users verify answers; they do not guarantee accuracy.

### Let knowledge change without changing the model

An assistant's knowledge should not become obsolete the moment a document is published.

Suppose a procedure changes, a measurement is corrected, or a user discovers that the assistant's answer reflects an outdated fact. With CiteWise, they can address this directly in conversation:

> Update knowledge: The new review deadline is Friday rather than Wednesday.

CiteWise proposes a knowledge update for approval. A confirmed update is stored with searchable metadata and embeddings, and can be used as evidence in subsequent chats. Saved entries can be replaced or removed, and cited separately from original documents.

This creates an explicit, inspectable mechanism for evolving knowledge without fine-tuning the language model or silently modifying the original source material.

### Make context a managed resource

CiteWise keeps conversation continuity through a combination of recent messages and a running summary of earlier exchanges. Users can compact a chat manually, and automatic compaction is triggered when the history budget is exceeded.

Retrieval supplies relevant knowledge on demand rather than placing the entire library in the prompt. This separates long-term knowledge from short-term conversation memory and helps smaller context windows remain useful.

### Build once, choose your inference infrastructure

CiteWise supports Ollama and OpenAI-compatible inference servers, including vLLM, SGLang, llama.cpp, and LM Studio. Chat and embedding models can be configured independently.

Hardware detection provides recommendations based on CPU, RAM, disk space, and supported GPUs, including NVIDIA, AMD, and Apple Silicon where supported by the selected backend.

The application does not need to be rewritten for each deployment environment. Model serving and accelerator configuration remain the responsibility of the inference backend.

### Put the assistant in the hands of the user

Every workspace includes a ready-to-use browser application with chat, organized projects, a document library, source inspection, saved knowledge, and background ingestion jobs.

For developers, the same system is accessible through an OpenAI-compatible chat completions API, REST endpoints, and a scriptable command-line interface.

## System design

```mermaid
flowchart TD
    A["Documents / transcripts / recordings"] --> B["Ingestion and collection indexes"]
    C["Confirmed knowledge"] --> D["Hybrid retrieval and ranking"]
    B --> D
    E["User question"] --> D
    E --> F["Conversation context"]
    G["Recent turns and compacted history"] --> F
    D --> H["Selected evidence and prompt"]
    F --> H
    H --> I["Ollama or OpenAI-compatible backend"]
    I --> J["Answer with evidence and citations"]
    E --> K["Proposed knowledge update"]
    K --> L["User approval"]
    L --> C
```

CiteWise does not introduce a new inference engine or train a new language model. It makes existing inference infrastructure usable as a complete knowledge application.

## Features

| Area | Capabilities |
| --- | --- |
| Inference | Local-first operation, hardware-aware configuration, independent chat and embedding endpoints, optional reasoning mode |
| Retrieval | Semantic embeddings, BM25, reciprocal rank fusion, collection-aware global ranking and source diversity |
| Knowledge | User-approved additions and replacements, persistent storage, topic/date search and removal |
| Context | Automatic and manual conversation compaction |
| Sources | Document citations, transcript excerpts, page previews and video timestamps where available |
| Ingestion | PDF, DOCX, HTML, Markdown, text, SRT, VTT, supported video links, optional audio/video transcription |
| Application | Browser chat, projects, Library, knowledge management and background jobs |
| Persistence | SQLite-backed chats, knowledge and caches, with local per-collection indexes |
| Integration | OpenAI-compatible endpoint, REST API, CLI and structured JSON output |

## Configure your models

The default Ollama setup uses lightweight Qwen models:

- Chat: `qwen3.5:0.8b`
- Embeddings: `qwen3-embedding:0.6b`

The default chat model is small so that it runs almost anywhere, and it can get details wrong. If your machine can run a larger model, switch to it; answers get noticeably better:

```bash
citewise doctor
citewise models list
citewise models use qwen3.5:4b
```

Actual memory usage depends on model quantization, context length, available memory, and the inference backend.

### Use vLLM, SGLang, or another model server

Start the desired inference server first, then connect CiteWise to it:

```bash
citewise init my-kb --backend openai --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.5-4B
```

CiteWise requires both a chat model and an embedding model. If your chat server does not serve embeddings, configure a separate endpoint in the existing `[models]` section of `citewise.toml` (add the two `embedding_` lines, which are not there by default). For example:

```toml
[models]
backend = "openai"
base_url = "http://127.0.0.1:8000/v1"
chat = "Qwen/Qwen3.5-4B"

embedding_backend = "ollama"
embedding_base_url = "http://127.0.0.1:11434"
embedding = "qwen3-embedding:0.6b"
```

This example requires a running Ollama instance with the embedding model available.

When changing the embedding model of an existing workspace, run `citewise index --force` to rebuild document indexes. Saved knowledge from the previous embedding model must be saved again before it can be retrieved by the new model.

## Structure your knowledge

A CiteWise workspace is a directory that contains both configuration and knowledge:

```text
my-kb/
├── citewise.toml
├── data/
│   ├── documents/
│   ├── lectures/
│   ├── papers/
│   └── reference/
└── .citewise/      # indexes, chats, saved knowledge, and jobs
```

Collections are represented by folders under `data/`. Give a collection a specific role, citation prefix, ranking weight, and speaker metadata by adding a `collection.toml` file:

```toml
title = "Technical lectures"
letter = "L"
role = "transcript"
weight = 0.05
speakers = ["Dr. Jane Smith"]
```

The role tells CiteWise how to treat the material. Without a `collection.toml`, it is guessed from the folder name (`lectures` becomes `transcript`, `papers` becomes `external`).

| Role | Use it for |
| --- | --- |
| `primary` | Your own or your organization's documents. Favored when sources are equally relevant. |
| `transcript` | Your own lectures, talks, and videos |
| `qa_transcript` | Calls and Q&A sessions. Participants' names are removed when CiteWise transcribes the recording. |
| `guest` | Talks and interviews by other people |
| `reference` | Textbooks and background material |
| `external` | Research papers and other outside work |

Configure the assistant's name, owner, instructions, inference backend, retrieval settings, and job policies in the workspace's `citewise.toml`.

### Audio and video

CiteWise can ingest supported video links and subtitles directly. To index local audio recordings, videos, or media without captions, install the optional media dependencies:

```bash
pip install "citewise[media] @ git+https://github.com/ravi-kot/citewise.git"
```

The media pipeline uses faster-whisper for transcription and supports speaker diarization with pyannote. To enable the diarization model, accept the terms of `pyannote/speaker-diarization-community-1` on Hugging Face and run `hf auth login`. Without it, transcripts have no speaker labels.

Video playlists and channels may also be added with `--watch` to check periodically for new material while the web application is running.

## Use CiteWise in your own application

While `citewise serve` is running, your assistant is also an OpenAI-compatible endpoint. If your app already uses the OpenAI client (`pip install openai`), only the address changes:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8484/v1",
    api_key="not-needed",
)

response = client.chat.completions.create(
    model="citewise",
    messages=[{"role": "user", "content": "How do I add a YouTube video?"}],
)

print(response.choices[0].message.content)
print(response.model_extra.get("citations", []))
```

The service exposes an additional `citations` field containing source metadata. REST endpoints also provide access to chat management, projects, the document library, saved knowledge, and background jobs.

### Command-line interface

| Command | Description |
| --- | --- |
| `citewise init [DIR]` | Create and configure a workspace |
| `citewise add SOURCE...` | Add and index files, folders, or links |
| `citewise serve` | Launch the web application and API |
| `citewise ask "question"` | Query workspace knowledge |
| `citewise index` | Update or rebuild collection indexes |
| `citewise doctor` | Diagnose setup and hardware |
| `citewise status` | Inspect workspace state |
| `citewise models list` | View configured and recommended models |
| `citewise models use NAME` | Change the chat model |
| `citewise jobs` | Inspect indexing and transcription jobs |
| `citewise voices add NAME FILE` | Register a reference voice for speaker identification |

Use `--json` with `ask`, `doctor`, `status`, and `jobs` for programmatic integrations. Select a workspace with `citewise -w DIR <command>`.

## Data control and deployment

The default setup runs inference and the application locally. After models and source data have been downloaded, local-only workflows can operate without a cloud AI service. Online source ingestion, optional live search, and remote inference require network access; remote endpoints may receive prompts and relevant knowledge.

To make a workspace accessible on a trusted local network:

```bash
citewise serve --host 0.0.0.0
```

A non-local binding requires an access token. Anyone with this token shares the same workspace, including its conversations and saved knowledge. There are no separate user accounts. Use HTTPS, appropriate network access controls, and filesystem permissions, and do not expose a workspace containing sensitive information without considering who can access it.

CiteWise does not encrypt its workspace files. Keep `.citewise/` private and out of version control.

## Development

```bash
git clone https://github.com/ravi-kot/citewise.git
cd citewise
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Tests use a simulated model backend, so a GPU or model downloads are not required.

Contributions, bug reports, and suggestions are welcome through [GitHub Issues](https://github.com/ravi-kot/citewise/issues).

## License

[Apache License 2.0](LICENSE)

---

The goal of CiteWise is simple: make it possible for anyone to build an assistant around the knowledge they value, with the models they choose, on the infrastructure they control.
