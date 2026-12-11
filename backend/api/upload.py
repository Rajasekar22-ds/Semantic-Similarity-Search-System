"""Dynamic semantic similarity search endpoint for newly uploaded unseen documents."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.config import ALLOWED_TOP_K, MAX_UPLOAD_FILES
from backend.schemas.request_response import (
    ModelName,
    UploadSearchResponse,
    UploadSearchResultItem,
)
from backend.services.model_loader import ModelNotLoadedError
from backend.utils.file_extractor import FileExtractionError, extract_text_from_file

router = APIRouter(prefix="/api", tags=["Upload & Test"])


@router.post("/upload-search", response_model=UploadSearchResponse)
async def upload_and_search(
    request: Request,
    query: Annotated[str, Form(...)],
    model_name: Annotated[ModelName, Form()] = "fasttext",
    top_k: Annotated[int, Form()] = 10,
    files: list[UploadFile] = File(...),
) -> UploadSearchResponse:
    if not query or not query.strip():
        raise HTTPException(status_code=422, detail="Search query cannot be empty.")

    if top_k < 1 or top_k > max(ALLOWED_TOP_K):
        raise HTTPException(status_code=422, detail="top_k must be between 1 and 50.")

    if not files:
        raise HTTPException(status_code=422, detail="Please upload at least one document.")

    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_UPLOAD_FILES} files can be uploaded at once.",
        )

    extracted_docs: list[dict[str, str]] = []
    for upload in files:
        filename = upload.filename or "untitled.txt"
        raw_bytes = await upload.read()
        try:
            text = extract_text_from_file(filename, raw_bytes)
        except FileExtractionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        extracted_docs.append({"filename": filename, "text": text})

    doc_service = request.app.state.doc_service
    try:
        output = doc_service.search_uploaded_documents(
            query=query.strip(),
            documents=extracted_docs,
            model_name=model_name,
            top_k=top_k,
            record_history=True,
        )
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadSearchResponse(
        query=output["query"],
        processed_query=output["processed_query"],
        selected_model=output["selected_model"],
        top_k=output["top_k"],
        total_uploaded=output["total_uploaded"],
        warnings=output["warnings"],
        results=[UploadSearchResultItem(**item) for item in output["results"]],
    )
