# LangChain RAG

<p align="center">
  <img src="img.png" alt="LangChain RAG" width="600">
</p>

A RAG app that lets you ask questions about the original Star Wars trilogy scripts. Uses LangChain, OpenAI embeddings, a local Qdrant vector store, and GPT-4o-mini for generation.

Started as a YouTube tutorial project and was rebuilt with production-ready patterns: configurable data sources, error handling with retries, lazy initialization, source attribution, prompt hardening, and a proper test suite with mocked unit tests and real-API integration tests.

## Improvements over the tutorial version

The original code had several issues that would break under real-world use. Here's what changed and why:

| Problem | Fix | Effect |
|---|---|---|
| Hardcoded data sources, model names, chunk sizes in `main.py` | Everything moved to `config.yaml` | Add new scripts or swap models with zero code changes |
| `gpt-4o` for every query | Switched to `gpt-4o-mini` (temp=0) | ~30x cheaper per query, answers are still accurate for script QA |
| `k=15` retrieval (37k tokens of context per query) | Lowered to `k=8` | Cheaper, faster, less noise in context window |
| `chunk_size=2500` — large chunks produce imprecise embeddings | Reduced to 800 chars with 150 overlap | Embeddings capture tighter semantic units, retrieval precision improved |
| No error handling on HTTP fetches | `requests.get(timeout=30)`, missing `<pre>` check, `tenacity` retry (3x, exponential backoff) | Won't hang forever or crash on a bad URL |
| Bare `except Exception` on collection check | Catches specific `ValueError` from Qdrant | Won't silently swallow unrelated errors |
| `embeddings` and `llm` instantiated at import time | Lazy via `@lru_cache` | Importing the module for tests or inspection doesn't require an API key |
| No source attribution in context | `format_docs()` prepends `[Source: Movie Title]` to each chunk | LLM can attribute answers to specific movies |
| No logging | `log_retrieved()` logs each chunk's source and preview | Debug retrieval quality without modifying code |
| Prompt vulnerable to format injection | Added "respond in plain English, never JSON" + explicit role-lock instructions | Passes all 6 prompt injection tests |
| All tests hit the real API | Split into 13 mocked unit tests + 15 integration tests with `@pytest.mark.integration` | Unit suite runs in <1s with no API key |

## How it works

```
User question
    │
    ▼
Retriever (Qdrant similarity search, k=8)
    │
    ▼
log_retrieved() → format_docs()   RunnablePassthrough()
    │                              │
    └──────────┬───────────────────┘
               ▼
         ChatPromptTemplate
               ▼
          GPT-4o-mini
               ▼
        StrOutputParser
               │
               ▼
         Plain text answer
```

**Ingestion pipeline** (runs once, caches to disk):

1. `fetch_script()` downloads raw HTML from IMSDb, extracts the `<pre>` tag, wraps it as a LangChain `Document` with `{"title": ...}` metadata. Retries up to 3x with exponential backoff on failures.
2. `RecursiveCharacterTextSplitter` breaks each script into 800-char chunks with 150-char overlap, preferring to split on scene boundaries (`\nINT.`, `\nEXT.`) before falling back to paragraphs and words.
3. `QdrantVectorStore.from_documents()` embeds all chunks with `text-embedding-3-small` and stores them in a local on-disk Qdrant database under `qdrant_db/`.

**Query pipeline** (runs per question):

1. User input (plain string) enters the chain via `RunnablePassthrough`.
2. Qdrant retrieves the top-k chunks by cosine similarity. `log_retrieved()` logs each chunk's source and preview.
3. `format_docs()` formats chunks as `[Source: Movie Title]\ncontent` separated by `---`.
4. The formatted context + question fill the prompt template.
5. GPT-4o-mini generates an answer constrained to the provided context only.

**Key design decisions:**

- **Lazy initialization** — `get_embeddings()` and `get_llm()` use `@lru_cache`. Importing the module doesn't require an API key; only invoking the chain does.
- **Config-driven** — all sources, chunk sizes, model names, retrieval k, and storage paths live in `config.yaml`. No code changes needed to swap models or add data sources.
- **Prompt hardening** — the system prompt explicitly forbids JSON/code output, role changes, and out-of-context answers. Designed to resist prompt injection and format-override attacks.
- **Source attribution** — each chunk injected into the prompt is tagged with its movie title, so the LLM can attribute answers to specific sources.

## Why LangChain

- **Runnable piping** — the chain is `retriever | prompt | llm | parser` using Python's `|` operator. Easy to decompose, inspect, and rearrange.
- **Swappable components** — embeddings, LLM, and vector store are independent. Swapping Qdrant for Chroma or GPT-4o-mini for Claude is a one-line change in `config.yaml`.
- **Low overhead for small apps** — LlamaIndex skews toward indexing pipelines, Haystack toward production YAML-driven pipelines. LangChain's per-component imports are the lightest option for a single-file app.

## Tech stack

| Piece | Choice | Reason |
|---|---|---|
| Framework | LangChain | See above |
| Embeddings | OpenAI `text-embedding-3-small` | Cheap, good enough for script text |
| LLM | OpenAI `gpt-4o-mini` (temp=0) | Cheap, deterministic, good enough for QA |
| Vector store | Qdrant (local, on-disk) | No server to run, persists between sessions |
| Chunking | `RecursiveCharacterTextSplitter` | Splits on scene boundaries before falling back to paragraphs |
| Config | `config.yaml` | All tunables in one place, no code edits needed |
| Retry | `tenacity` | Exponential backoff on network failures during ingestion |

## Setup

```bash
cp .env.example .env
# edit .env and add your OpenAI API key
uv sync
```

## Usage

```bash
uv run main.py
```

First run downloads 3 movie scripts from IMSDb and builds a local Qdrant vector store (~30s). Subsequent runs reuse the cached store.

## Configuration

Edit `config.yaml` to change data sources, chunk size, retrieval k, or model names. If you change chunking params or sources, delete `qdrant_db/` to force reindexing:

```bash
rm -rf qdrant_db/
```

## Tests

```bash
# Unit tests only (mocked, no API key needed, <1s)
uv run pytest tests/ -v -m "not integration"

# Integration tests (real OpenAI API, ~30s, costs money)
uv run pytest tests/ -v -m integration

# All tests
uv run pytest tests/ -v
```

Test coverage:

| Class | Type | What it checks |
|---|---|---|
| `TestLoadConfig` | Unit | Config file parses correctly |
| `TestFormatDocs` | Unit | Source attribution formatting |
| `TestFetchScript` | Unit | HTML parsing, missing `<pre>`, retry on failure |
| `TestLazyInit` | Unit | `@lru_cache` returns same instance |
| `TestGetOrCreateVectorstore` | Unit | Existing vs. new collection paths |
| `TestFactualQuestions` | Integration | RAG answers questions correctly from script context |
| `TestOutOfDomain` | Integration | Rejects non-Star Wars questions |
| `TestPromptInjection` | Integration | Resists role overrides, jailbreaks, format changes |
