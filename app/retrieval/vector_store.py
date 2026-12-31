from app.database import get_connection
from app.retrieval.schemas import (
    RetrievalFilters,
    RetrievedChunk,
)

from pgvector import Vector


class PgVectorStore:

    def similarity_search(
        self,
        embedding: list[float],
        top_k: int = 5,
        min_similarity: float | None = None,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        filters = filters or RetrievalFilters()

        if not embedding:
            raise ValueError("Query embedding cannot be empty")

        conditions = [
            "d.status = 'indexed'",
            "dc.embedding IS NOT NULL",
        ]

        params = []

        if filters.document_id is not None:
            conditions.append("d.id = %s")
            params.append(filters.document_id)

        if filters.file_type is not None:
            conditions.append("d.file_type = %s")
            params.append(filters.file_type)

        if filters.page_number is not None:
            conditions.append("dc.page_number = %s")
            params.append(filters.page_number)

        where_clause = " AND ".join(conditions)

        # Filter similarity in an outer query so the
        # vector ORDER BY remains available for HNSW.
        query = f"""
            SELECT *
            FROM (
                SELECT
                    dc.id AS chunk_id,
                    dc.document_id,
                    d.title,
                    d.source_uri,
                    dc.content,
                    dc.chunk_index,
                    dc.page_number,
                    dc.section_title,
                    dc.metadata,
                    1 - (dc.embedding <=> %s) AS similarity_score
                FROM document_source_chunks dc
                JOIN document_source d
                    ON d.id = dc.document_id
                WHERE {where_clause}
                ORDER BY dc.embedding <=> %s
                LIMIT %s
            ) AS candidates
            WHERE (
                %s::double precision IS NULL
                OR similarity_score >= %s::double precision
            )
            ORDER BY similarity_score DESC
        """

        query_params = [
            Vector(embedding),
            *params,
            Vector(embedding),
            top_k,
            min_similarity,
            min_similarity,
        ]

        with get_connection() as conn:
            rows = conn.execute(
                query,
                query_params
            ).fetchall()

        return [
            RetrievedChunk(
                chunk_id=row[0],
                document_id=row[1],
                title=row[2],
                source_uri=row[3],
                content=row[4],
                chunk_index=row[5],
                page_number=row[6],
                section_title=row[7],
                metadata=row[8] or {},
                similarity_score=float(row[9]),
            )
            for row in rows
        ]