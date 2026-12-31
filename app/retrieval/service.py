from app.retrieval.retriever import SemanticRetriever
from app.retrieval.schemas import (
    RetrievalRequest,
    RetrievalResponse,
)


class RetrievalService:

    def __init__(self):
        self.retriever = SemanticRetriever()

    def search(
        self,
        request: RetrievalRequest,
    ) -> RetrievalResponse:

        results = self.retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            min_similarity=request.min_similarity,
            filters=request.filters,
        )

        return RetrievalResponse(
            query=request.query,
            total_results=len(results),
            results=results,
        )