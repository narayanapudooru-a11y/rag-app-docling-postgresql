from app.database import get_connection
from app.retrieval.schemas import (
    RetrievalFilters,
    RetrievedChunk,
)


class KeywordStore:
    """PostgreSQL full-text keyword retrieval."""

    def search(
        self,
        query: str,
        top_k: int = 20,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:

        if not query.strip():
            return []

        filters = filters or RetrievalFilters()

        conditions = [
            "d.status = 'indexed'",
            "dc.search_vector @@ websearch_to_tsquery('english', %s)",
        ]

        params = [query]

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

        sql = f"""
            SELECT
                dc.id,
                dc.document_id,
                d.title,
                d.source_uri,
                dc.content,
                dc.chunk_index,
                dc.page_number,
                dc.section_title,
                dc.metadata,
                ts_rank_cd(
                    dc.search_vector,
                    websearch_to_tsquery('english', %s)
                ) AS keyword_score
            FROM document_source_chunks dc
            JOIN document_source d
                ON d.id = dc.document_id
            WHERE {where_clause}
            ORDER BY keyword_score DESC, dc.id
            LIMIT %s
        """

        query_params = [
            query,
            *params,
            top_k,
        ]

        with get_connection() as conn:
            rows = conn.execute(
                sql,
                query_params,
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
            ) for row in rows
        ]