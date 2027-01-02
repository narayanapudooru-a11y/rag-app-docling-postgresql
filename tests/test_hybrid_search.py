from uuid import uuid4
from unittest.mock import patch

from app.retrieval.schemas import RetrievedChunk
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid_retriever import HybridRetriever


def make_chunk(chunk_id, score):
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=uuid4(),
        title="Test Document",
        source_uri="upload://sha256/test",
        content="Test content",
        chunk_index=0,
        page_number=1,
        section_title="Test",
        similarity_score=score,
        metadata={},
    )


def test_rrf_combines_duplicate_chunks():
    a = make_chunk(uuid4(), 0.95)
    b = make_chunk(uuid4(), 0.85)
    c = make_chunk(uuid4(), 0.70)

    semantic = [a, b]
    keyword = [b, c]

    results = reciprocal_rank_fusion(
        semantic_results=semantic,
        keyword_results=keyword,
        top_k=3,
    )

    assert len(results) == 3
    assert results[0].chunk.chunk_id == b.chunk_id
    assert results[0].semantic_rank == 2
    assert results[0].keyword_rank == 1


def test_hybrid_retriever():
    retriever = HybridRetriever()

    chunk = make_chunk(uuid4(), 0.9)

    with patch.object(
        retriever.semantic_retriever,
        "retrieve",
        return_value=[chunk],
    ), patch.object(
        retriever.keyword_store,
        "search",
        return_value=[chunk],
    ):
        results = retriever.retrieve(
            query="What is RAG?",
            top_k=5,
        )

    assert len(results) == 1
    assert results[0].semantic_rank == 1
    assert results[0].keyword_rank == 1


def test_empty_results():
    results = reciprocal_rank_fusion([], [])

    assert results == []