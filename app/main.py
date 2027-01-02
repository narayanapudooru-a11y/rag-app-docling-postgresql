import hashlib
import tempfile
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, UploadFile
from pgvector import Vector

from app.config import settings
from app.database import get_connection
from app.embeddings import embed_texts
from app.ingestion import ingest_document
from app.api.retrieval_routes import router as retrieval_router
from app.api.hybrid_routes import router as hybrid_router


app = FastAPI(
    title="Docling RAG Ingestion API",
    version="1.0.0"
)

app.include_router(
    retrieval_router,
    prefix="/api/v1",
    tags=["Retrieval"]
)
app.include_router(
    hybrid_router,
    prefix="/api/v1",
    tags=["Hybrid Retrieval"],
)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx"}


@app.get("/health")
def health():
    with get_connection() as conn:
        conn.execute("SELECT 1")

    return {"status": "healthy"}


@app.post("/documents/ingest")
def ingest(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Supported formats: PDF, DOCX, PPTX"
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024

    # The example uses a temporary file so Docling can
    # read the uploaded document from a filesystem path.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"upload{suffix}"

        total = 0
        digest = hashlib.sha256()

        with path.open("wb") as output:
            while data := file.file.read(1024 * 1024):
                total += len(data)

                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds upload size limit"
                    )

                digest.update(data)
                output.write(data)

        if total == 0:
            raise HTTPException(
                status_code=400,
                detail="Empty file"
            )

        # Content-addressed URI identifies the uploaded bytes.
        source_uri = f"upload://sha256/{digest.hexdigest()}"

        try:
            return ingest_document(
                path=path,
                source_uri=source_uri,
                title=filename
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc)
            ) from exc


@app.get("/documents/{document_id}")
def get_document(document_id: UUID):
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, title, source_uri, status,
                   chunk_count, indexed_at
            FROM document_source
            WHERE id = %s
            """,
            (document_id,)
        ).fetchone()

    if not row:
        raise HTTPException(404, "Document not found")

    return {
        "id": str(row[0]),
        "title": row[1],
        "source_uri": row[2],
        "status": row[3],
        "chunk_count": row[4],
        "indexed_at": row[5]
    }


@app.get("/search")
def search(query: str, limit: int = 5):
    if not query.strip():
        raise HTTPException(400, "Query cannot be empty")

    limit = max(1, min(limit, 20))
    embedding = Vector(embed_texts([query])[0])

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                d.title,
                c.content,
                c.page_number,
                c.section_title,
                1 - (c.embedding <=> %s) AS similarity
            FROM document_source_chunks c
            JOIN document_source d ON d.id = c.document_id
            WHERE d.status = 'indexed'
            ORDER BY c.embedding <=> %s
            LIMIT %s
            """,
            (embedding, embedding, limit)
        ).fetchall()

    return {
        "query": query,
        "results": [
            {
                "title": row[0],
                "content": row[1],
                "page_number": row[2],
                "section_title": row[3],
                "similarity": row[4]
            }
            for row in rows
        ]
    }