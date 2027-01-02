# Architecture

## Overview

The service is a synchronous FastAPI application. It processes an uploaded
document in the request, converts it to contextual chunks, obtains embeddings,
and stores the document and chunks in PostgreSQL. Search embeds a query and
orders indexed chunks by pgvector cosine distance. Retrieval is exposed through
the versioned `POST /api/v1/retrieve` endpoint; the application also retains the
legacy `GET /search` endpoint. `POST /api/v1/hybrid-retrieve` adds PostgreSQL
full-text keyword retrieval and merges semantic and keyword ranks with weighted
reciprocal rank fusion.

```mermaid
flowchart LR
    Client -->|HTTP upload| API[FastAPI app.main]
    Client -->|POST /api/v1/retrieve| Routes[app.api.retrieval_routes]
    Client -->|POST /api/v1/hybrid-retrieve| HybridRoutes[app.api.hybrid_routes]
    API -->|Upload bytes| Temp[Temporary file]
    Temp --> Ingestion[app.ingestion]
    Ingestion --> Docling[Docling converter + HybridChunker]
    Ingestion --> Embeddings[app.embeddings]
    Routes --> Retrieval[Retrieval service + semantic retriever]
    HybridRoutes --> Hybrid[Hybrid retriever]
    Hybrid --> Semantic[Semantic retriever]
    Hybrid --> Keyword[PostgreSQL keyword store]
    Retrieval --> Embeddings
    Semantic --> Embeddings
    Embeddings -->|OpenAI-compatible API| Model[Ollama at localhost:11434]
    Ingestion -->|psycopg + pgvector| DB[(PostgreSQL + pgvector)]
    API -->|lookup / legacy vector search| DB
    Retrieval --> VectorStore[app.retrieval.vector_store]
    VectorStore -->|cosine vector search| DB
    Keyword -->|English full-text query| DB
```

## Components

### API (`app/main.py`)

- `GET /health` opens a database connection and executes `SELECT 1`.
- `POST /documents/ingest` validates the extension, streams the uploaded file
  into a temporary directory, enforces `MAX_UPLOAD_MB`, calculates a SHA-256
  digest, then calls the ingestion service.
- `GET /documents/{document_id}` retrieves document indexing metadata.
- `GET /search` embeds the query, wraps it as `pgvector.Vector`, and uses the
  `<=>` cosine-distance operator to rank chunks. The requested result limit is
  clamped to 1–20.

The upload endpoint accepts `.pdf`, `.docx`, and `.pptx` files. The temporary
file is removed when request handling leaves its context manager.

### Versioned retrieval (`app/api/retrieval_routes.py`,
`app/retrieval/`)

- `POST /api/v1/retrieve` accepts a query, `top_k`, an optional minimum
  similarity, and optional document ID, file type, and page number filters.
- `RetrievalService` delegates to `SemanticRetriever`, which embeds the query
  and passes it to `PgVectorStore`.
- `PgVectorStore` wraps the query embedding in `pgvector.Vector` for both SQL
  vector operands. This ensures psycopg sends a pgvector value rather than a
  numeric array, so PostgreSQL can resolve the `<=>` operator against the
  `VECTOR` column.
- The vector query orders candidates by cosine distance for HNSW use, then
  applies the optional similarity threshold and returns chunks ordered by
  descending similarity.
- The request schema requires a whitespace-trimmed query of 1–4000 characters.
  The response contains the query, result count, and matching chunks.

### Hybrid retrieval (`app/api/hybrid_routes.py`,
`app/retrieval/hybrid_retriever.py`)

- `POST /api/v1/hybrid-retrieve` runs a semantic candidate search and a
  PostgreSQL keyword search using the same filters.
- `KeywordStore` uses `websearch_to_tsquery('english', ...)` and
  `ts_rank_cd` against a `document_source_chunks.search_vector` tsvector.
- `HybridRetriever` accepts configurable result limits, candidate limits,
  semantic and keyword weights, and the RRF constant.
- `reciprocal_rank_fusion` combines duplicate chunk IDs across both ranked
  lists and retains the semantic rank and keyword rank for each fused result.
- Candidate counts and top-K validation prevent a fusion result from requesting
  fewer candidates than the final result count. At least one of the two weights
  must be positive.

### Ingestion (`app/ingestion.py`)

1. Calculate the file hash and derive its file type.
2. Check for an already indexed source with the same URI and file hash; if
   found, return a skipped result.
3. Convert the document using `DocumentConverter`.
4. Chunk with `HybridChunker`, retaining contextualized text, the last heading,
   page provenance, and chunk metadata.
5. Request embeddings in batches of 32 and verify the result count and vector
   dimensions.
6. In one database transaction, upsert the document as `processing`, replace
   its existing chunks, then mark the document `indexed` with its chunk count
   and timestamp.

The upload route builds source URIs as
`upload://sha256/<digest>`, so identical file bytes map to the same source URI.

### Embeddings (`app/embeddings.py`)

The module calls the OpenAI Python client's embeddings API. Its base URL is
currently hard-coded to `http://localhost:11434/v1`; the model name and
requested dimensions come from application settings. The current client uses
the local placeholder API key `ollama`.

### Database (`app/database.py`)

Each connection is created with psycopg and registers pgvector's adapters.
Search parameters are represented with `pgvector.Vector` so PostgreSQL resolves
the vector distance operator rather than treating the embedding as a numeric
array.

## Data model

The checked-in [`schema.sql`](./schema.sql) defines:

- `document_source`: source identity, file hash/type, status, metadata, chunk count,
  and timestamps.
- `document_source_chunks`: chunk text and metadata, document foreign key, and
  `VECTOR(1536)` embedding.
- An HNSW cosine index over chunk embeddings and supporting indexes for
  document IDs and file hashes.

### Hybrid search schema requirement

The keyword store queries `document_source_chunks.search_vector` with
`websearch_to_tsquery` and `ts_rank_cd`. The checked-in schema currently does
not define that column or its GIN index. Add a maintained tsvector column and
index before enabling the hybrid endpoint, for example through a generated
column or trigger.

The database vector dimension must also match `EMBEDDING_DIMENSIONS`, which
defaults to 1536 and matches the checked-in schema.

## Configuration and dependencies

`app/config.py` loads settings from environment variables and `.env`:

- `DATABASE_URL` is required for PostgreSQL.
- `OPENAI_API_KEY` is required by the settings model, although the current
  embedding client uses its own local placeholder key.
- `EMBEDDING_MODEL` defaults to `qwen3-embedding:4b`.
- `EMBEDDING_DIMENSIONS` defaults to `1536`.
- `MAX_UPLOAD_MB` defaults to `25`.

The embedding service URL is not configurable through settings yet.

## Operational characteristics

- Conversion and embedding happen before the document write transaction.
- Document-row and chunk updates are committed atomically.
- The API endpoints are synchronous and FastAPI executes them in its worker
  thread pool.
- Database, embedding-service, and conversion errors other than the explicitly
  translated upload errors can surface as HTTP 500 responses.
- A database and an embedding service must both be reachable for ingestion;
  search also requires the embedding service and database.
