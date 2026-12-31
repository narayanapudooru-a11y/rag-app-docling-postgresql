from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict


class RetrievalFilters(BaseModel):
    document_id: UUID | None = None
    file_type: str | None = None
    page_number: int | None = Field(default=None, ge=1)


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=50)
    min_similarity: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0
    )
    filters: RetrievalFilters = Field(
        default_factory=RetrievalFilters
    )


class RetrievedChunk(BaseModel):
    chunk_id: UUID
    document_id: UUID
    title: str
    source_uri: str
    content: str
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    similarity_score: float
    metadata: dict = Field(default_factory=dict)


class RetrievalResponse(BaseModel):
    query: str
    total_results: int
    results: list[RetrievedChunk]