from unittest.mock import MagicMock, patch
from uuid import uuid4

from app.retrieval.keyword_store import KeywordStore


def test_keyword_search_returns_chunks():
    chunk_id = uuid4()
    document_id = uuid4()

    row = (
        chunk_id,
        document_id,
        "RAG Guide",
        "upload://sha256/example",
        "Hybrid retrieval combines search methods.",
        0,
        1,
        "Introduction",
        {"chunking_strategy": "hybrid"},
        0.75,
    )

    connection = MagicMock()
    connection.execute.return_value.fetchall.return_value = [row]

    context = MagicMock()
    context.__enter__.return_value = connection

    with patch(
        "app.retrieval.keyword_store.get_connection",
        return_value=context,
    ):
        results = KeywordStore().search(
            query="hybrid retrieval",
            top_k=5,
        )

    assert len(results) == 1
    assert results[0].chunk_id == chunk_id
    assert results[0].document_id == document_id
    assert results[0].content == row[4]
    assert results[0].similarity_score == 0.75