from app.embeddings import embed_texts
from app.retrieval.schemas import (
    RetrievalFilters,
    RetrievedChunk,
)
from app.retrieval.vector_store import PgVectorStore


class SemanticRetriever:

    def __init__(self):
        self.vector_store = PgVectorStore()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float | None = None,
        filters: RetrievalFilters | None = None,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        query_embedding = embed_texts([query])[0]

        return self.vector_store.similarity_search(
            embedding=query_embedding,
            top_k=top_k,
            min_similarity=min_similarity,
            filters=filters,
        )