"""Session search history endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas.request_response import ClearHistoryResponse, HistoryListResponse

router = APIRouter(prefix="/api", tags=["Search History"])


@router.get("/history", response_model=HistoryListResponse)
def get_search_history(request: Request) -> HistoryListResponse:
    doc_service = request.app.state.doc_service
    entries = doc_service.get_history()
    return HistoryListResponse(total_searches=len(entries), history=entries)


@router.delete("/history", response_model=ClearHistoryResponse)
def clear_search_history(request: Request) -> ClearHistoryResponse:
    doc_service = request.app.state.doc_service
    cleared = doc_service.clear_history()
    return ClearHistoryResponse(
        message="Session search history cleared successfully.",
        cleared_count=cleared,
    )
