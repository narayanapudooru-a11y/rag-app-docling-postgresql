# RAG Ingestion API

A FastAPI service that accepts PDF, DOCX, and PPTX uploads, extracts and chunks
their content with Docling, creates embeddings through an OpenAI-compatible
embedding endpoint, and stores chunks in PostgreSQL with pgvector for semantic
search. It also supports PostgreSQL full-text keyword search and combines
semantic and keyword results with weighted reciprocal rank fusion.

See [architecture.md](./architecture.md) for component responsibilities, data
flow, and the current database schema contract.

## Features

- Upload document files with a configurable size limit (25 MB by default).
- Identify uploaded bytes with a SHA-256 content-addressed source URI.
- Convert documents and create contextual chunks with Docling's
  `HybridChunker`.
- Generate embeddings in batches and store chunk metadata and vectors.
- Skip ingestion when the same source URI is already indexed with the same
  file hash.
- Retrieve indexed chunks by cosine distance, with optional similarity
  thresholds and document, file-type, or page filters.
- Combine semantic vector search and PostgreSQL full-text keyword search into
  a ranked hybrid result set.

## Requirements

- Python 3.14 or newer.
- [`uv`](https://docs.astral.sh/uv/) for dependency management.
- PostgreSQL with the pgvector extension.
- An OpenAI-compatible embedding service. The current client is configured for
  Ollama at `http://localhost:11434/v1` and uses the model
  `qwen3-embedding:4b` by default.

## Configuration

Create a `.env` file in the project root:

```dotenv
DATABASE_URL=postgresql://user:password@localhost:5432/rag
OPENAI_API_KEY=local
```

`DATABASE_URL` is used by psycopg to connect to PostgreSQL. `OPENAI_API_KEY` is
currently required by application settings, but the embedding client is
configured with a local Ollama URL and a local placeholder key. The embedding
URL is currently hard-coded in `app/embeddings.py`.

The following settings can also be supplied as environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `qwen3-embedding:4b` | Embedding model name sent to the embedding service |
| `EMBEDDING_DIMENSIONS` | `1536` | Expected embedding size; must match the database vector column |
| `MAX_UPLOAD_MB` | `25` | Maximum accepted upload size |

## Database setup

The database must have the pgvector extension and the
`document_source` and `document_source_chunks` tables used by the application.
[`schema.sql`](./schema.sql) provisions those table names and a 1536-dimensional
HNSW cosine index.

The schema's vector column is `VECTOR(1536)`. If
`EMBEDDING_DIMENSIONS` changes, update the database column to the same dimension.

Enable PostgreSQL full-text search once on the existing database before using
`POST /api/v1/hybrid-retrieve`:

```sql
ALTER TABLE document_source_chunks
ADD COLUMN IF NOT EXISTS search_vector TSVECTOR
GENERATED ALWAYS AS (
    to_tsvector('english', content)
) STORED;

CREATE INDEX IF NOT EXISTS idx_chunks_search_vector
ON document_source_chunks
USING GIN (search_vector);

ANALYZE document_source_chunks;
```

The generated column is maintained by PostgreSQL whenever `content` changes,
so existing chunks and future ingestion results are immediately available to
keyword search. The GIN index accelerates full-text matching.

## Install and run

From the project root:

```powershell
uv sync
uv run uvicorn app.main:app --reload
```

The API is served at `http://127.0.0.1:8000`. Interactive API documentation is
available at `http://127.0.0.1:8000/docs`.

## API

### `GET /health`

Checks that the API can connect to PostgreSQL.

### `POST /documents/ingest`

Upload one PDF, DOCX, or PPTX file as multipart form data:

```powershell
curl.exe -F "file=@.\handbook.pdf" http://127.0.0.1:8000/documents/ingest
```

The route rejects unsupported extensions with `415`, empty files with `400`,
and files exceeding the configured size limit with `413`. A document without
usable extracted text returns `422`. Successful ingestion reports the document
ID, indexing status, chunk count, and file hash; an unchanged indexed upload is
reported as skipped.

### `GET /documents/{document_id}`

Returns document metadata and indexing status for the given UUID.

### `GET /search`

Legacy search endpoint. Embeds the supplied query and returns the nearest
indexed chunks:

```text
GET /search?query=What%20is%20RBAC%3F&limit=5
```

`limit` defaults to 5 and is bounded to 1 through 20. Each result includes the
document title, chunk text, page and section information, and similarity score.

### `POST /api/v1/retrieve`

Embeds a query and returns matching indexed chunks. For example:

```json
{
  "query": "What is RBAC?",
  "top_k": 5,
  "min_similarity": 0.5,
  "filters": {
    "file_type": "pdf",
    "page_number": 2
  }
}
```

`query` is required, whitespace-trimmed, and must contain 1–4000 characters.
`top_k` defaults to 5 and must be between 1 and 50; `min_similarity` is
optional and must be between -1 and 1. The optional `filters` object accepts
`document_id` (UUID), `file_type`, and `page_number` (positive integer). The
response includes the query, result count, and chunks with document metadata,
content, and cosine similarity scores.

### `POST /api/v1/hybrid-retrieve`

Runs semantic and keyword retrieval for the same query, then merges both ranked
lists using weighted reciprocal rank fusion:

```json
{
  "query": "What is RAG?",
  "top_k": 5,
  "candidate_k": 20,
  "semantic_weight": 0.6,
  "keyword_weight": 0.4,
  "rrf_k": 60,
  "filters": {
    "file_type": "pdf",
    "page_number": 2
  }
}
```

`query` accepts 1–4000 characters. `top_k` is 1–50, `candidate_k` is 1–200,
and `candidate_k` must be greater than or equal to `top_k`. Semantic and
keyword weights are 0–1 and at least one must be positive. `rrf_k` is 1–1000.
The response reports the fused RRF score and the chunk's rank in either retrieval
list, where applicable.

## Project layout

```text
app/
  api/            Versioned retrieval API routes
  config.py       Environment-backed settings
  database.py     PostgreSQL connections and pgvector registration
  embeddings.py   OpenAI-compatible embedding client
  ingestion.py    Conversion, chunking, embedding, and persistence
  main.py         Ingestion, lookup, and legacy search routes
  retrieval/      Retrieval schemas, service, retriever, and vector store
schema.sql        PostgreSQL and pgvector schema
architecture.md   System architecture and data flow
```