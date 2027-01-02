from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from app.retrieval.schemas import RetrievalFilters
from app.retrieval.hybrid_retriever import HybridRetriever


router = APIRouter()

retriever = HybridRetriever()


class HybridRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=4000)

    top_k: int = Field(default=5, ge=1, le=50)

    candidate_k: int = Field(default=20, ge=1, le=200)

    semantic_weight: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
    )

    keyword_weight: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
    )

    rrf_k: int = Field(default=60, ge=1, le=1000)

    filters: RetrievalFilters = Field(
        default_factory=RetrievalFilters
    )


class HybridChunkResponse(BaseModel):
    chunk_id: UUID
    document_id: UUID
    title: str
    source_uri: str
    content: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    metadata: dict

    rrf_score: float
    semantic_rank: int | None
    keyword_rank: int | None


class HybridResponse(BaseModel):
    query: str
    total_results: int
    results: list[HybridChunkResponse]


@router.post(
    "/hybrid-retrieve",
    response_model=HybridResponse,
    summary="Hybrid semantic and keyword retrieval",
)
def hybrid_retrieve(
    request: HybridRequest,
) -> HybridResponse:

    if request.candidate_k < request.top_k:
        raise HTTPException(
            status_code=422,
            detail="candidate_k must be >= top_k",
        )

    if request.semantic_weight + request.keyword_weight <= 0:
        raise HTTPException(
            status_code=422,
            detail="At least one retrieval weight must be positive",
        )

    try:
        fused_results = retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            filters=request.filters,
            semantic_weight=request.semantic_weight,
            keyword_weight=request.keyword_weight,
            rrf_k=request.rrf_k,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    results = []

    for item in fused_results:
        chunk = item.chunk

        results.append(
            HybridChunkResponse(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                title=chunk.title,
                source_uri=chunk.source_uri,
                content=chunk.content,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                metadata=chunk.metadata,
                rrf_score=item.rrf_score,
                semantic_rank=item.semantic_rank,
                keyword_rank=item.keyword_rank,
            )
        )

    return HybridResponse(
        query=request.query,
        total_results=len(results),
        results=results,
    )