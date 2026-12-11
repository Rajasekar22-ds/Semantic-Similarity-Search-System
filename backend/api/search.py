"""Semantic similarity search endpoint for the existing dataset."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.schemas.request_response import SearchRequest, SearchResponse, SearchResultItem
from backend.services.model_loader import ModelNotLoadedError

router = APIRouter(prefix="/api", tags=["Semantic Search"])


@router.post("/search", response_model=SearchResponse)
def search_existing_documents(payload: SearchRequest, request: Request) -> SearchResponse:
    doc_service = request.app.state.doc_service
    try:
        output = doc_service.search_dataset(
            query=payload.query,
            model_name=payload.model_name,
            top_k=payload.top_k,
            record_history=True,
        )
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SearchResponse(
        query=output["query"],
        processed_query=output["processed_query"],
        selected_model=output["selected_model"],
        top_k=output["top_k"],
        total_searched=output["total_searched"],
        warnings=output["warnings"],
        results=[SearchResultItem(**item) for item in output["results"]],
    )
