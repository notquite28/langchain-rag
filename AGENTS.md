# AGENTS.md

## Commands

- Run app: `uv run main.py`
- Run all tests: `uv run pytest tests/ -v --tb=short`
- Run unit tests only (no API calls): `uv run pytest tests/ -v -m "not integration"`
- Run integration tests only: `uv run pytest tests/ -v -m integration`
- Run a single test: `uv run pytest tests/test_rag.py::TestFormatDocs::test_includes_source_title -v`
- Add dependency: `uv add <package>` (prod) / `uv add --dev <package>` (dev)
- No linter, formatter, or typecheck is configured.

## Environment

- Requires `OPENAI_API_KEY` in `.env` (see `.env.example`). Loaded via `python-dotenv` at module level in `main.py` — any import of `main` triggers `load_dotenv()`.
- `get_embeddings()` and `get_llm()` are lazily initialized via `@lru_cache`. Importing `main` does not require a valid API key; calling these functions does.

## Architecture

Single-file LangChain RAG app, configured via `config.yaml`:

- `main.py` — all app logic. Key exports: `build_chain(vectorstore)`, `get_or_create_vectorstore()`, `load_config()`, `get_embeddings()`, `get_llm()`, `fetch_script()`, `format_docs()`.
- `config.yaml` — data sources, chunking params, retrieval k, model names, storage paths. Change this instead of editing code.
- `tests/test_rag.py` — unit tests (mocked, fast) + integration tests (real API, `@pytest.mark.integration`).
- `qdrant_db/` — local Qdrant vector database, persisted on disk. Auto-created on first run.

## Testing

- **Unit tests** (mocked): `TestLoadConfig`, `TestFormatDocs`, `TestFetchScript`, `TestLazyInit`, `TestGetOrCreateVectorstore`. Run in <1s with no API key.
- **Integration tests**: `TestFactualQuestions`, `TestOutOfDomain`, `TestPromptInjection`. Hit real OpenAI API. Expect ~5 min and real API costs.
- The `chain` fixture is session-scoped and only created for integration test classes.
- Integration tests use `gpt-4o-mini` (from config).

## Gotchas

- `chain.invoke()` takes a plain string, not a dict. The chain routes input via `RunnablePassthrough` to both the retriever and the question placeholder.
- First run fetches scripts from the web and creates the vector store. Subsequent runs reuse `qdrant_db/`.
- After changing `config.yaml` (e.g. chunk size, sources), delete `qdrant_db/` to force reindexing.
- `fetch_script` retries up to 3 times with exponential backoff on network errors.
