from app.retrieval.retriever import SemanticRetriever
from app.retrieval.keyword_store import KeywordStore
from app.retrieval.fusion import (
    FusedResult,
    reciprocal_rank_fusion,
)
from app.retrieval.schemas import RetrievalFilters


class HybridRetriever:

    def __init__(self):
        self.semantic_retriever = SemanticRetriever()
        self.keyword_store = KeywordStore()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        filters: RetrievalFilters | None = None,
        semantic_weight: float = 0.6,
        keyword_weight: float = 0.4,
        rrf_k: int = 60,
    ) -> list[FusedResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        if candidate_k < top_k:
            raise ValueError(
                "candidate_k must be greater than or equal to top_k"
            )

        filters = filters or RetrievalFilters()

        semantic_results = self.semantic_retriever.retrieve(
            query=query,
            top_k=candidate_k,
            filters=filters,
        )

        keyword_results = self.keyword_store.search(
            query=query,
            top_k=candidate_k,
            filters=filters,
        )

        return reciprocal_rank_fusion(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
            rrf_k=rrf_k,
            top_k=top_k,
        )