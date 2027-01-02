from dataclasses import dataclass
from uuid import UUID

from app.retrieval.schemas import RetrievedChunk


@dataclass
class FusedResult:
    chunk: RetrievedChunk
    rrf_score: float
    semantic_rank: int | None = None
    keyword_rank: int | None = None


def reciprocal_rank_fusion(
    semantic_results: list[RetrievedChunk],
    keyword_results: list[RetrievedChunk],
    semantic_weight: float = 0.6,
    keyword_weight: float = 0.4,
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[FusedResult]:
    """Combine two ranked result lists using weighted RRF."""

    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if semantic_weight < 0 or keyword_weight < 0:
        raise ValueError("Weights cannot be negative")

    if semantic_weight + keyword_weight <= 0:
        raise ValueError("At least one weight must be positive")

    fused: dict[UUID, FusedResult] = {}

    for rank, chunk in enumerate(semantic_results, start=1):
        chunk_id = chunk.chunk_id

        if chunk_id in fused:
            continue

        fused[chunk_id] = FusedResult(
            chunk=chunk,
            rrf_score=semantic_weight / (rrf_k + rank),
            semantic_rank=rank,
        )

    for rank, chunk in enumerate(keyword_results, start=1):
        chunk_id = chunk.chunk_id

        if chunk_id in fused:
            if fused[chunk_id].keyword_rank is None:
                fused[chunk_id].rrf_score += (
                    keyword_weight / (rrf_k + rank)
                )
                fused[chunk_id].keyword_rank = rank
        else:
            fused[chunk_id] = FusedResult(
                chunk=chunk,
                rrf_score=keyword_weight / (rrf_k + rank),
                keyword_rank=rank,
            )

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            -item.rrf_score,
            str(item.chunk.chunk_id),
        ),
    )

    return ranked[:top_k]