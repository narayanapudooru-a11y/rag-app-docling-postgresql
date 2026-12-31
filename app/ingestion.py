import hashlib
import json
import tempfile
from pathlib import Path

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

from app.config import settings
from app.database import get_connection
from app.embeddings import embed_texts


converter = DocumentConverter()
chunker = HybridChunker()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def extract_chunks(path: Path) -> list[dict]:
    result = converter.convert(str(path))
    doc = result.document

    output = []

    for chunk in chunker.chunk(dl_doc=doc):
        text = chunker.contextualize(chunk=chunk).strip()

        if not text:
            continue

        headings = list(getattr(chunk.meta, "headings", None) or [])
        doc_items = getattr(chunk.meta, "doc_items", None) or []

        pages = []

        for item in doc_items:
            for provenance in getattr(item, "prov", None) or []:
                page = getattr(provenance, "page_no", None)
                if page is not None:
                    pages.append(int(page))

        page_number = min(pages) if pages else None

        output.append({
            "content": text,
            "section_title": headings[-1] if headings else None,
            "page_number": page_number,
            "metadata": {
                "headings": headings,
                "pages": sorted(set(pages)),
                "chunking_strategy": "hybrid"
            }
        })

    return output


def ingest_document(
    path: Path,
    source_uri: str,
    title: str
) -> dict:
    file_hash = sha256_file(path)
    file_type = path.suffix.lower().lstrip(".")

    # Conversion and embedding happen before modifying indexed data.
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, file_hash, status
                FROM document_source
                WHERE source_uri = %s
                """,
                (source_uri,)
            )
            existing = cur.fetchone()

            if (
                existing
                and existing[1] == file_hash
                and existing[2] == "indexed"
            ):
                return {
                    "document_id": str(existing[0]),
                    "status": "skipped",
                    "reason": "Document unchanged"
                }

    chunks = extract_chunks(path)

    if not chunks:
        raise ValueError("No usable text chunks extracted")

    # Batch embeddings to avoid a single oversized request.
    batch_size = 32
    embeddings = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        embeddings.extend(
            embed_texts([chunk["content"] for chunk in batch])
        )

    if len(embeddings) != len(chunks):
        raise RuntimeError("Embedding count mismatch")

    for embedding in embeddings:
        if len(embedding) != settings.embedding_dimensions:
            raise RuntimeError("Embedding dimension mismatch")

    # All database changes are committed atomically.
    with get_connection() as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO document_source (
                        title, source_uri, file_hash,
                        file_type, status, metadata
                    )
                    VALUES (%s, %s, %s, %s, 'processing', %s)
                    ON CONFLICT (source_uri)
                    DO UPDATE SET
                        title = EXCLUDED.title,
                        file_hash = EXCLUDED.file_hash,
                        file_type = EXCLUDED.file_type,
                        status = 'processing',
                        metadata = EXCLUDED.metadata,
                        updated_at = NOW(),
                        error_message = NULL
                    RETURNING id
                    """,
                    (
                        title,
                        source_uri,
                        file_hash,
                        file_type,
                        json.dumps({
                            "embedding_model": settings.embedding_model,
                            "chunking_strategy": "hybrid"
                        })
                    )
                )

                document_id = cur.fetchone()[0]

                cur.execute(
                    "DELETE FROM document_source_chunks WHERE document_id = %s",
                    (document_id,)
                )

                for index, (chunk, embedding) in enumerate(
                    zip(chunks, embeddings)
                ):
                    cur.execute(
                        """
                        INSERT INTO document_source_chunks (
                            document_id,
                            chunk_index,
                            content,
                            embedding,
                            token_count,
                            section_title,
                            page_number,
                            metadata
                        )
                        VALUES (
                            %s, %s, %s, %s,
                            %s, %s, %s, %s
                        )
                        """,
                        (
                            document_id,
                            index,
                            chunk["content"],
                            embedding,
                            None,
                            chunk["section_title"],
                            chunk["page_number"],
                            json.dumps(chunk["metadata"])
                        )
                    )

                cur.execute(
                    """
                    UPDATE document_source
                    SET status = 'indexed',
                        chunk_count = %s,
                        indexed_at = NOW(),
                        updated_at = NOW(),
                        error_message = NULL
                    WHERE id = %s
                    """,
                    (len(chunks), document_id)
                )

    return {
        "document_id": str(document_id),
        "status": "indexed",
        "chunk_count": len(chunks),
        "file_hash": file_hash
    }