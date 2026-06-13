# Vector Ingestion Pipeline

A production-grade example project demonstrating robust data ingestion into a vector store — covering traditional ETL patterns, text chunking, embedding generation, and vector store management, with a full CI/CD pipeline.

---

## Architecture

```
┌──────────────┐    ┌─────────────┐    ┌──────────┐    ┌──────────┐    ┌─────────────┐
│  Extractors  │───▶│ Transformer │───▶│  Chunker │───▶│ Embedder │───▶│ VectorStore │
│ JSON/CSV/TXT │    │ clean/norm  │    │ recursive│    │ ST / stub│    │  ChromaDB   │
└──────────────┘    └─────────────┘    └──────────┘    └──────────┘    └─────────────┘
        └────────────────────────────────────────────────────────────────────┘
                                  IngestionPipeline
```

The pipeline is intentionally layered so each stage can be swapped independently — plug in a different extractor, chunking strategy, or embedding model without touching the rest.

---

## Project Structure

```
vector/
├── ingestion/
│   ├── extractors.py      # Pull raw documents from JSON, CSV, or plain-text files
│   ├── transformers.py    # Clean and normalise text (HTML stripping, whitespace, Unicode)
│   ├── chunker.py         # Split documents into overlapping chunks (recursive strategy)
│   └── embedder.py        # Generate embedding vectors (sentence-transformers or stub)
├── store/
│   └── vector_store.py    # ChromaDB wrapper: upsert, similarity search, delete, stats
├── pipeline/
│   └── pipeline.py        # Orchestrates the full ETL → embed → load flow
├── tests/                 # Unit and integration tests (pytest)
├── data/
│   ├── sample_docs.json   # Six technical documents (JSON format)
│   └── sample_docs.csv    # Three additional documents (CSV format)
├── .devcontainer/         # VS Code Dev Container config (Podman-compatible, uses compose.yml)
├── .github/workflows/
│   └── ci.yml             # GitHub Actions: lint → test matrix → smoke test
├── compose.yml            # Docker / Podman Compose: ChromaDB server + app service
├── .env.example           # Connection environment variable reference
├── main.py                # CLI entry point: `ingest` and `search` commands
├── Makefile               # Developer shortcuts
├── pyproject.toml         # Ruff and pytest configuration
└── requirements.txt       # Runtime and dev dependencies
```

---

## Quickstart

### Local (virtualenv)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Ingest all sample documents
python main.py ingest

# Query the vector store
python main.py search "what is a vector database"
python main.py search "ETL pipeline best practices" --top-k 5
```

### Persistent storage

By default the vector store is in-memory and lost on exit. Pass `--persist` to keep it on disk:

```bash
python main.py --persist ./chroma_db ingest
python main.py --persist ./chroma_db search "chunking strategies"
```

### Docker / Podman Compose (ChromaDB server)

Start the ChromaDB server in the background, then run ingestion against it:

```bash
# Docker
docker compose up chroma -d

# Podman
podman-compose up chroma -d
# or: podman compose up chroma -d  (Podman v4.7+ ships a built-in compose)

# Point the app at the running server and ingest
CHROMA_HOST=localhost CHROMA_PORT=8000 python main.py ingest
CHROMA_HOST=localhost CHROMA_PORT=8000 python main.py search "vector database"

# Tear down
docker compose down          # keeps the chroma_data volume
docker compose down -v       # also removes the volume
```

The `app` service in `compose.yml` is gated behind the `devcontainer` profile so it only starts when VS Code Dev Containers activates it — `compose up` without `--profile devcontainer` starts ChromaDB only.

### Dev Container (Podman or Docker)

Open the project in VS Code and select **Dev Containers: Reopen in Container**. The devcontainer config references `compose.yml`, so ChromaDB starts automatically alongside the editor container. The `CHROMA_HOST=chroma` environment variable is already set inside the container.

For Podman, expose the socket before opening VS Code:

```bash
export DOCKER_HOST=unix://$XDG_RUNTIME_DIR/podman/podman.sock
```

The `--userns=keep-id` run argument prevents file permission issues under rootless Podman.

### VectorStore connection priority

`VectorStore` resolves its ChromaDB connection in this order:

| Priority | Trigger | Mode |
|---|---|---|
| 1 | `CHROMA_HOST` env var (or `host=` arg) | HTTP client → remote server |
| 2 | `CHROMA_PERSIST_DIR` env var (or `persist_directory=` arg) | Embedded persistent |
| 3 | Neither | In-memory ephemeral (tests / local dev) |

```bash
# Remote server
CHROMA_HOST=localhost python main.py ingest

# Local disk
CHROMA_PERSIST_DIR=./chroma_db python main.py ingest

# In-memory (default, lost on exit)
python main.py ingest
```

---

## Pipeline Stages

### 1. Extract

Three extractors cover the most common source formats:

| Class | Source | Key options |
|---|---|---|
| `JSONExtractor` | JSON array file | `id_field`, `content_field` |
| `CSVExtractor` | CSV file | `id_col`, `content_col` |
| `PlainTextExtractor` | Plain text file | — (file stem becomes the doc id) |

Each extractor yields `RawDocument(id, content, metadata)` objects so the downstream stages are source-agnostic.

```python
from ingestion.extractors import JSONExtractor

for doc in JSONExtractor().extract("data/sample_docs.json"):
    print(doc.id, doc.content[:60])
```

### 2. Transform

`TextTransformer` applies a deterministic sequence of cleaning steps:

1. Strip HTML tags
2. Normalise Unicode (NFKC)
3. Collapse whitespace

```python
from ingestion.transformers import TextTransformer

clean = TextTransformer().transform(doc)
```

### 3. Chunk

`RecursiveChunker` splits text by progressively finer separators — paragraph → line → sentence → word → character — until every piece fits within `chunk_size`. Adjacent chunks share `chunk_overlap` characters of context so sentences that span a boundary appear in at least one chunk.

```python
from ingestion.chunker import RecursiveChunker

chunker = RecursiveChunker(chunk_size=512, chunk_overlap=64)
chunks = chunker.chunk(text, doc_id="my_doc", metadata={"source": "blog"})
```

Choosing chunk parameters:

| Goal | Guidance |
|---|---|
| Higher precision | Smaller `chunk_size` (128–256) |
| More context per result | Larger `chunk_size` (512–1024) |
| Avoid losing cross-boundary sentences | Set `chunk_overlap` to ~10–15% of `chunk_size` |

### 4. Embed

Two embedders ship out of the box:

**`SentenceTransformerEmbedder`** — production embedder using [`sentence-transformers`](https://www.sbert.net/). Default model is `all-MiniLM-L6-v2` (384 dimensions, ~22 M parameters, good speed/quality tradeoff for English).

```python
from ingestion.embedder import SentenceTransformerEmbedder

embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2", batch_size=32)
vectors = embedder.embed(["semantic search", "vector database"])
```

**`RandomEmbedder`** — deterministic hash-based stub that produces normalised vectors without loading a model. Used in all unit and CI tests for speed.

Both implement the `Embedder` ABC so they are interchangeable.

### 5. Store (VectorStore)

`VectorStore` wraps ChromaDB with a clean interface:

```python
from store.vector_store import VectorStore

store = VectorStore(collection_name="documents", persist_directory="./chroma_db")

# Upsert
store.upsert(ids=[...], embeddings=[...], documents=[...], metadatas=[...])

# Similarity search (returns SearchResult list)
results = store.search(query_embedding, n_results=5)

# Hybrid: similarity + metadata filter
results = store.search(query_embedding, n_results=5, where={"category": "databases"})

# Manage
store.delete_by_doc("doc_001")   # remove all chunks for a document
store.get_stats()                # {"collection": "...", "count": 42}
store.reset()                    # wipe the collection
```

`SearchResult` fields: `chunk_id`, `doc_id`, `text`, `score` (cosine similarity 0–1), `metadata`.

### 6. Pipeline (orchestration)

`IngestionPipeline` wires all stages together. It handles per-document errors without aborting the run, and returns a `PipelineResult` with counts and any error messages.

```python
from ingestion.chunker import RecursiveChunker
from ingestion.embedder import SentenceTransformerEmbedder
from ingestion.extractors import JSONExtractor
from ingestion.transformers import TextTransformer
from pipeline.pipeline import IngestionPipeline
from store.vector_store import VectorStore

pipeline = IngestionPipeline(
    chunker=RecursiveChunker(chunk_size=512, chunk_overlap=64),
    embedder=SentenceTransformerEmbedder("all-MiniLM-L6-v2"),
    store=VectorStore("my_collection", persist_directory="./chroma_db"),
    transformer=TextTransformer(),
)

result = pipeline.run(JSONExtractor().extract("data/sample_docs.json"))
print(result.docs_processed, result.vectors_upserted, result.success)
```

---

## Testing

```bash
# All tests
pytest

# With coverage report
pytest --cov=. --cov-report=term-missing

# Single module
pytest tests/test_chunker.py -v
```

Tests use `RandomEmbedder` and an in-memory ChromaDB instance — no model download or disk I/O required. The test suite covers:

| File | What it tests |
|---|---|
| `test_extractors.py` | JSON, CSV, plain-text extraction; metadata mapping |
| `test_chunker.py` | Chunk sizes, IDs, overlap, paragraph boundary respect |
| `test_embedder.py` | Vector dimension, normalisation, determinism, batch shape |
| `test_vector_store.py` | Upsert idempotency, search scoring, metadata filtering, delete |
| `test_pipeline.py` | End-to-end ingestion, HTML stripping, error resilience |

---

## CI/CD

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs three jobs on every push and pull request:

```
push / PR
    │
    ├── lint          ruff check + ruff format --check
    │
    ├── test          pytest --cov (Python 3.10, 3.11, 3.12 matrix)
    │      └── upload coverage → Codecov
    │
    └── integration-ingest   (runs after test)
           full pipeline smoke test using RandomEmbedder
           asserts docs_processed == 6 and vectors_upserted > 0
```

Run the same checks locally:

```bash
make lint        # ruff check + format check
make lint-fix    # auto-fix lint and format issues
make test        # pytest
make test-cov    # pytest with coverage
```

---

## Extending the Project

**Add a new data source** — implement the extractor interface:

```python
from ingestion.extractors import RawDocument
from typing import Iterator

class MyExtractor:
    def extract(self, source: str) -> Iterator[RawDocument]:
        ...
        yield RawDocument(id=..., content=..., metadata={...})
```

**Swap the embedding model** — subclass `Embedder`:

```python
from ingestion.embedder import Embedder

class OpenAIEmbedder(Embedder):
    def embed(self, texts: list[str]) -> list[list[float]]:
        # call openai.embeddings.create(...)
        ...
```

**Use a different vector store** — replace `VectorStore` with any class that exposes `upsert`, `search`, `delete_by_doc`, and `get_stats`.

---

## Dependencies

| Package | Purpose |
|---|---|
| `chromadb` | Embedded vector store (HNSW index, cosine similarity) |
| `sentence-transformers` | Pre-trained embedding models |
| `pandas` | Optional — available for tabular data transformations |
| `pytest` / `pytest-cov` | Test runner and coverage |
| `ruff` | Linter and formatter |
