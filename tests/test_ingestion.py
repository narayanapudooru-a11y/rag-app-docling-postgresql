import hashlib
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch
from uuid import uuid4

import pytest

from app import ingestion


def _mock_connection(fetchone_values):
    connection = MagicMock()
    cursor = MagicMock()
    connection.__enter__.return_value = connection
    connection.cursor.return_value.__enter__.return_value = cursor
    connection.transaction.return_value.__enter__.return_value = None
    cursor.fetchone.side_effect = fetchone_values
    return connection, cursor


def test_sha256_file_hashes_file_contents(tmp_path):
    content = b"ingestion test document"
    path = tmp_path / "document.pdf"
    path.write_bytes(content)

    assert ingestion.sha256_file(path) == hashlib.sha256(content).hexdigest()


def test_extract_chunks_skips_empty_text_and_collects_metadata(tmp_path):
    path = tmp_path / "document.pdf"
    doc = object()
    chunk = SimpleNamespace(
        meta=SimpleNamespace(
            headings=["Chapter", "Section"],
            doc_items=[
                SimpleNamespace(
                    prov=[
                        SimpleNamespace(page_no=4),
                        SimpleNamespace(page_no=2),
                    ]
                ),
                SimpleNamespace(prov=[SimpleNamespace(page_no=4)]),
            ],
        )
    )

    with (
        patch("app.ingestion.converter") as converter,
        patch("app.ingestion.chunker") as chunker,
    ):
        converter.convert.return_value.document = doc
        chunker.chunk.return_value = [object(), chunk]
        chunker.contextualize.side_effect = ["  ", "  Extracted text  "]

        result = ingestion.extract_chunks(path)

    converter.convert.assert_called_once_with(str(path))
    chunker.chunk.assert_called_once_with(dl_doc=doc)
    assert result == [
        {
            "content": "Extracted text",
            "section_title": "Section",
            "page_number": 2,
            "metadata": {
                "headings": ["Chapter", "Section"],
                "pages": [2, 4],
                "chunking_strategy": "hybrid",
            },
        }
    ]


def test_ingest_document_skips_unchanged_indexed_document(tmp_path):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"same document")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    document_id = uuid4()
    connection, _ = _mock_connection(
        [(document_id, digest, "indexed")]
    )

    with (
        patch("app.ingestion.get_connection", return_value=connection) as get_connection,
        patch("app.ingestion.extract_chunks") as extract_chunks,
        patch("app.ingestion.embed_texts") as embed_texts,
    ):
        result = ingestion.ingest_document(path, "upload://document", "doc")

    assert result == {
        "document_id": str(document_id),
        "status": "skipped",
        "reason": "Document unchanged",
    }
    get_connection.assert_called_once()
    extract_chunks.assert_not_called()
    embed_texts.assert_not_called()


def test_ingest_document_persists_chunks_and_batches_embeddings(tmp_path):
    path = tmp_path / "document.PDF"
    path.write_bytes(b"new document")
    document_id = uuid4()
    lookup_connection, _ = _mock_connection([None])
    write_connection, write_cursor = _mock_connection([(document_id,)])
    chunks = [
        {
            "content": f"chunk {index}",
            "section_title": "Section",
            "page_number": 1,
            "metadata": {"pages": [1]},
        }
        for index in range(33)
    ]
    embeddings = [
        [[float(index), 0.0] for index in range(32)],
        [[32.0, 0.0]],
    ]

    with (
        patch(
            "app.ingestion.get_connection",
            side_effect=[lookup_connection, write_connection],
        ) as get_connection,
        patch("app.ingestion.extract_chunks", return_value=chunks),
        patch("app.ingestion.embed_texts", side_effect=embeddings) as embed_texts,
        patch("app.ingestion.settings.embedding_dimensions", 2),
    ):
        result = ingestion.ingest_document(path, "upload://document", "doc")

    assert result == {
        "document_id": str(document_id),
        "status": "indexed",
        "chunk_count": 33,
        "file_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    assert get_connection.call_count == 2
    assert embed_texts.call_args_list == [
        call([f"chunk {index}" for index in range(32)]),
        call(["chunk 32"]),
    ]

    chunk_inserts = [
        execute_call.args[1]
        for execute_call in write_cursor.execute.call_args_list
        if "INSERT INTO document_source_chunks" in execute_call.args[0]
    ]
    assert [params[1] for params in chunk_inserts] == list(range(33))
    assert [params[3] for params in chunk_inserts] == [
        [float(index), 0.0] for index in range(33)
    ]


def test_ingest_document_rejects_documents_without_chunks(tmp_path):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"no text")
    connection, _ = _mock_connection([None])

    with (
        patch("app.ingestion.get_connection", return_value=connection) as get_connection,
        patch("app.ingestion.extract_chunks", return_value=[]),
        patch("app.ingestion.embed_texts") as embed_texts,
        pytest.raises(ValueError, match="No usable text chunks extracted"),
    ):
        ingestion.ingest_document(path, "upload://document", "doc")

    get_connection.assert_called_once()
    embed_texts.assert_not_called()


@pytest.mark.parametrize(
    ("embeddings", "error"),
    [
        ([], "Embedding count mismatch"),
        ([[0.1]], "Embedding dimension mismatch"),
    ],
)
def test_ingest_document_rejects_invalid_embeddings(
    tmp_path,
    embeddings,
    error,
):
    path = tmp_path / "document.pdf"
    path.write_bytes(b"document")
    connection, _ = _mock_connection([None])
    chunks = [
        {
            "content": "text",
            "section_title": None,
            "page_number": None,
            "metadata": {},
        }
    ]

    with (
        patch("app.ingestion.get_connection", return_value=connection) as get_connection,
        patch("app.ingestion.extract_chunks", return_value=chunks),
        patch("app.ingestion.embed_texts", return_value=embeddings),
        patch("app.ingestion.settings.embedding_dimensions", 2),
        pytest.raises(RuntimeError, match=error),
    ):
        ingestion.ingest_document(path, "upload://document", "doc")

    get_connection.assert_called_once()