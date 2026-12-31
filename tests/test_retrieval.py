from unittest.mock import patch

from app.retrieval.schemas import (
    RetrievalRequest,
    RetrievalResponse,
)
from app.retrieval.service import RetrievalService


def test_retrieval_request_defaults():
    request = RetrievalRequest(query="What is RAG?")

    assert request.top_k == 5
    assert request.min_similarity is None
    assert request.filters.document_id is None


def test_empty_retrieval_results():
    service = RetrievalService()

    request = RetrievalRequest(
        query="What is RAG?",
        top_k=5,
    )

    with patch.object(
        service.retriever,
        "retrieve",
        return_value=[],
    ):
        response = service.search(request)

    assert isinstance(response, RetrievalResponse)
    assert response.total_results == 0
    assert response.results == []