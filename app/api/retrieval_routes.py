from fastapi import APIRouter, HTTPException

from app.retrieval.schemas import (
    RetrievalRequest,
    RetrievalResponse,
)
from app.retrieval.service import RetrievalService


router = APIRouter()

service = RetrievalService()


@router.post(
    "/retrieve",
    response_model=RetrievalResponse,
    summary="Retrieve relevant document chunks",
)
def retrieve_documents(request: RetrievalRequest):

    try:
        return service.search(request)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc