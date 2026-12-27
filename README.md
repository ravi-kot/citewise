# CiteWise

**The missing application layer between open-weight AI models and useful, everyday intelligence.**

Open-weight models made AI something you can own. CiteWise makes it something you can use every day: an assistant that runs on your own hardware, knows your material, shows its sources, and remembers what you teach it.

## Vision

Anyone can now download a capable language model and run it on their own machine. That is a remarkable shift, but a model by itself is only raw capability. It has never read your documents. It cannot show you where an answer came from. Correct it today, and it will have forgotten by the next conversation.

Inference engines such as [Ollama](https://ollama.com), [vLLM](https://github.com/vllm-project/vllm), and [SGLang](https://github.com/sgl-project/sglang) have made it practical to *run* these models. Making them *useful* is still left to each developer, who has to assemble document ingestion, embeddings, retrieval, memory, citations, and an interface, and then make it all fit the hardware at hand.

**CiteWise is that layer, ready to use.**

| Layer | What it gives you | Provided by |
| --- | --- | --- |
| **Everyday intelligence** | Answers you can check, from knowledge you control | Your assistant |
| **Application layer** | Knowledge, retrieval, memory, citations, web app, and API | **CiteWise** |
| **Inference engine** | Efficient model serving | Ollama, vLLM, SGLang, llama.cpp |
| **Open-weight model** | Language and reasoning | Qwen by default, or another model your engine serves |
| **Hardware** | Compute you control | Laptop, workstation, or server |

Four principles shape it:

- **It knows your world.** Point it at a folder of documents, notes, lectures, and recordings. That becomes what the assistant knows.
- **It shows its work.** Answers cite the page, passage, or video moment behind them, so trust can come from checking.
- **It learns from you.** Correct it in conversation, approve the change, and later answers can build on it. No retraining.
- **It stays yours.** By default, the model, the knowledge, and the conversations all stay on your machine.

We believe every person, team, and field of expertise should be able to have an assistant like this, without giving up their data and without an engineering team to build it. With CiteWise, it starts with a folder of files and a few commands.

## Features

| Feature | Description |
| --- | --- |
| Local-first inference | Run inference on your own machine with Ollama, or connect to a self-hosted model server. |
| Hardware-aware setup | Detect CPU, RAM, disk space, and supported GPUs; recommend models that fit available resources. |
| Backend-independent interface | Connect chat and embedding models through Ollama or OpenAI-compatible endpoints, including vLLM, SGLang, llama.cpp, and LM Studio. |
| Personal web application | Create a named assistant with a browser-based chat, organized conversations, a document library, saved knowledge, and source previews. |
| Hybrid RAG | Combine semantic vector search and BM25 keyword retrieval, with cross-collection ranking, deduplication, and source diversity. |
| Source-grounded answers | Trace answers to source documents, pages, transcript excerpts, and video timestamps where available. |
| Editable knowledge base | Add, replace, search, or remove persistent knowledge. Confirm conversational corrections before they affect future answers. |
| Context compaction | Automatically summarize older exchanges, retain recent conversation context, and manually compact long conversations when needed. |
| Local persistence | Store chats, knowledge, and ingestion caches in SQLite and maintain collection indexes as local files. No separate vector database service is required. |
| Document and media ingestion | Ingest PDF, DOCX, Markdown, HTML, text, subtitles, and supported video links; optionally transcribe audio and video locally. |
| Developer API | Use an OpenAI-compatible chat completions endpoint, an application REST API, or a scriptable command-line interface. |

## Quick start

**Requirements:** Python 3.10 or newer, sufficient disk space for the models and indexes, and a local or reachable inference backend.

```bash
pip install git+https://github.com/ravi-kot/citewise.git

citewise init my-kb --demo --name "My Assistant"
cd my-kb
citewise serve
```

Open **http://127.0.0.1:8484** if the browser does not open automatically.

The initializer checks your hardware and offers to install Ollama or download the default models if necessary. The `--demo` flag includes a short sample document.

Add your own material using the web application's Library or the CLI:

```bash
citewise add report.pdf notes/ --to documents
citewise add "https://www.youtube.com/watch?v=VIDEO_ID" --to videos

citewise ask "How do I add a YouTube video?"      # the demo guide answers this one
```

Run `citewise doctor` to diagnose model availability, configuration, hardware, indexing, and other setup issues.

For an AI-agent-assisted installation, see [INSTRUCTIONS.md](INSTRUCTIONS.md).

<details>
<summary>Install from source</summary>

```bash
git clone https://github.com/ravi-kot/citewise.git
cd citewise
uv sync
uv run citewise init my-kb --demo
uv run citewise -w my-kb serve
```

Alternatively, install the cloned repository in a Python virtual environment using `pip install -e .`.

</details>

## How it works

```mermaid
flowchart TD
    Sources["Documents, notes, recordings and video links"] --> Ingest["Parse, transcribe and chunk"]
    Ingest --> Index["Collection indexes: embeddings and text"]
    User["Chat UI / CLI / API"] --> Retrieve["Hybrid retrieval"]
    Index --> Retrieve
    Knowledge["Persistent, user-approved knowledge"] --> Retrieve
    Retrieve --> Rank["Rank, deduplicate and select evidence"]
    Rank --> Context["Evidence and conversation context"]
    Memory["Conversation summary and recent messages"] --> Context
    Context --> LLM["Configurable inference backend"]
    LLM --> Answer["Answer with source citations"]
    Answer --> User
    User --> Approval["Propose and confirm knowledge updates"]
    Approval --> Knowledge
```

### Retrieval and ranking

CiteWise maintains an independent index for each collection. At query time, it computes a shared query embedding and searches collections using both cosine similarity and BM25. Reciprocal rank fusion combines the two retrieval methods.

Candidates are then ranked across collections, taking into account relevance, collection roles, requested speakers, and recency where available. Near-duplicate passages are removed, and a diversity-aware selection limits how much evidence comes from any one source.

Instead of passing the entire document library to the model, CiteWise passes a compact selection of relevant evidence along with the conversation context. By default, the retrieval target is eight passages, with a maximum of two per source during the main ranking stage.

The model is instructed to ground its answers in this evidence. Citation identifiers are checked against retrieved sources, and insufficient evidence can result in a response explaining that the answer could not be found. Citations make verification easier; they do not guarantee factual accuracy.

### Knowledge that evolves through conversation

A personal assistant needs more than static document retrieval. Its knowledge may change as the user corrects a fact, establishes a preference, or records a new decision.

For example, in the chat interface, enter:

> Update knowledge: Our engineering review takes place on Tuesday, not Thursday.

CiteWise presents a proposed knowledge update for confirmation. You can save it, replace a related entry when appropriate, or cancel the update.

Confirmed knowledge is stored separately from the source documents, with metadata and embeddings for retrieval. Future answers can use the correction as evidence, marked with citations such as `[K1]`. You can also search saved knowledge by topic or date and remove items through the interface.

This is an application-level knowledge update, not model fine-tuning. Original source documents remain intact.

### Conversation context

Long conversations do not need to be sent to the model in their entirety. CiteWise maintains a running summary of older messages and preserves recent exchanges for follow-up questions. Compaction is triggered when the configured history budget is exceeded, and users can also trigger it manually.

Conversation memory and saved knowledge serve different purposes: conversation memory maintains continuity within a chat, while confirmed knowledge is available for retrieval across chats in the same workspace.

## Hardware and inference backends

CiteWise is designed to minimize hardware-specific application code. It detects available system resources and supports CPU-only systems, NVIDIA and AMD GPUs, and Apple Silicon through compatible inference backends.

| Backend | Typical deployment |
| --- | --- |
| Ollama (default) | Local laptops and workstations, including CPU-only setups |
| vLLM | Self-hosted model servers and higher-throughput inference |
| SGLang | Self-hosted model servers for scalable or optimized inference |
| Other OpenAI-compatible servers | Custom deployments using llama.cpp, LM Studio, or another compatible server |

The default configuration uses lightweight Qwen models:

- Chat: `qwen3.5:0.8b`
- Embeddings: `qwen3-embedding:0.6b`

Larger models can be selected based on memory availability, latency, and workload requirements:

```bash
citewise models list
citewise models use qwen3.5:4b
```

Use `citewise doctor` for hardware-specific recommendations. Actual model fit depends on quantization, context size, backend, and available memory.

### Connect to an existing inference server

For vLLM, SGLang, or another OpenAI-compatible server, configure CiteWise with the endpoint and model names it serves:

```bash
citewise init my-kb --backend openai --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.5-4B
```

The inference server must already be running. Both chat completions and embeddings must be available, either through the same endpoint or separately. For example, run chat on vLLM or SGLang and use Ollama for embeddings by setting these values in `citewise.toml` (add the two `embedding_` lines that are not there yet):

```toml
[models]
backend = "openai"
base_url = "http://127.0.0.1:8000/v1"
chat = "Qwen/Qwen3.5-4B"
embedding_backend = "ollama"
embedding_base_url = "http://127.0.0.1:11434"
embedding = "qwen3-embedding:0.6b"
```

Ensure the embedding model is available on Ollama. If you change the embedding model for an existing workspace, rebuild the document indexes with `citewise index --force`. Saved knowledge is tied to the embedding model it was saved with: entries saved under the old model are not used in answers until you save them again.

CiteWise abstracts how the application communicates with the inference backend; the backend still handles model serving, accelerator support, and its own runtime configuration.

## Knowledge base organization

Each CiteWise workspace is independent:

```text
my-kb/
├── citewise.toml
├── data/
│   ├── documents/
│   ├── videos/
│   ├── reference/
│   └── papers/
└── .citewise/          # generated indexes, chats, saved knowledge and jobs
```

Every folder under `data/` is a collection, which allows users to keep different sources or types of knowledge separate. An optional `collection.toml` defines its role, citation prefix, ranking weight, and speaker metadata.

| Collection role | Example |
| --- | --- |
| `primary` | A user's own writing, company procedures, or technical documentation |
| `transcript` | Lectures, presentations, or recorded discussions |
| `qa_transcript` | Office hours, coaching calls, or recorded question-and-answer sessions |
| `guest` | Interviews or contributions from other experts |
| `reference` | Textbooks and background material |
| `external` | Research papers or material from external authors |

Example `data/videos/collection.toml`:

```toml
title = "Engineering lectures"
letter = "L"
role = "transcript"
weight = 0.05
speakers = ["Dr. Jane Smith"]
```

CiteWise gives different roles sensible ranking weights, rather than treating every source as equally authoritative. You can set the assistant's name, the owner of the primary material, and additional instructions in `citewise.toml`.

### Document, audio, and video support

- **Documents:** PDF, DOCX, HTML, Markdown, and plain text.
- **Transcripts:** SRT and VTT subtitles, captioned video links, and text transcripts.
- **Video and audio:** Local transcription with the optional media dependencies.
- **YouTube:** Add video, playlist, or channel links. Use `--watch` to check for new recordings periodically while the application is running.

For local recordings and media without captions:

```bash
pip install "citewise[media] @ git+https://github.com/ravi-kot/citewise.git"
```

The media pipeline uses faster-whisper for transcription and supports speaker diarization with pyannote. Speaker diarization requires accepting the terms of `pyannote/speaker-diarization-community-1` on Hugging Face and running `hf auth login` once; without it, transcripts have no speaker labels.

Transcription and indexing jobs are queued in the background when using the web application. Transcription can run automatically, during a scheduled quiet period, or be disabled according to the workspace configuration.

## Developer integration

CiteWise exposes an OpenAI-compatible API, so applications can consume the retrieval-and-generation pipeline without implementing it themselves.

Start the service with `citewise serve`, install the OpenAI Python client if needed, and connect to the local API:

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

The response includes a custom `citations` field with source metadata. The application also exposes REST endpoints for chats, projects, knowledge, documents, and background jobs.

### CLI reference

| Command | Purpose |
| --- | --- |
| `citewise init [DIR]` | Initialize a workspace and configure inference |
| `citewise add SOURCE...` | Add and index files, directories, or links |
| `citewise serve` | Launch the web application and API |
| `citewise ask "question"` | Ask a knowledge-grounded question from the terminal |
| `citewise index` | Rebuild or update collection indexes |
| `citewise doctor` | Diagnose hardware, configuration, and model availability |
| `citewise status` | Inspect collections, indexed passages, and saved knowledge |
| `citewise models list` | Display configured models and hardware recommendations |
| `citewise models use NAME` | Switch the chat model |
| `citewise jobs` | Inspect background indexing and transcription jobs |
| `citewise voices add NAME FILE` | Register a reference voice for speaker identification |

The `ask`, `status`, `doctor`, and `jobs` commands support `--json` output for automation. Use `citewise -w DIR <command>` to select a workspace from another directory.

## Use cases

- **Personal knowledge assistant:** Search across notes, saved documents, recordings, and user-approved facts.
- **Research assistant:** Explore research papers and technical reports with traceable citations.
- **Enterprise knowledge assistant:** Build an internal interface for product documentation, standard operating procedures, and technical knowledge.
- **Educational assistant:** Retrieve explanations and references from textbooks, lecture recordings, and course material.
- **Domain expert assistant:** Provide an assistant based on an individual's own publications, talks, and approved guidance while distinguishing primary and external sources.

## Privacy and deployment

By default, CiteWise binds to localhost and uses local inference. Once models and source material are available, local-only workflows do not require a cloud AI service.

Network access may be needed to download models, import online material, refresh watched sources, use optional PubMed search, or communicate with a remote inference endpoint. With a remote backend, both prompts and retrieved evidence may be transmitted to that server.

To share the web app on a trusted network:

```bash
citewise serve --host 0.0.0.0
```

CiteWise requires an access token when binding to a non-local interface. There are no separate user accounts: everyone with the token shares the same workspace, including its chats and saved knowledge. Use HTTPS and appropriate network controls before exposing an instance outside a trusted environment. The workspace is not encrypted by CiteWise; use disk encryption and filesystem permissions for sensitive data.

Keep `.citewise/` out of version control. It contains generated indexes, chats, saved knowledge, and other private application state.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

The test suite uses a simulated model backend so it can run without downloading language models or requiring a GPU.

Contributions, bug reports, and suggestions are welcome through [GitHub Issues](https://github.com/ravi-kot/citewise/issues).

## License

CiteWise is licensed under the [Apache License 2.0](LICENSE).
