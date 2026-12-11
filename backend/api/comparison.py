"""Side-by-side model comparison endpoint for FastText vs Word2Vec."""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request, UploadFile

from backend.config import MAX_UPLOAD_FILES, MODEL_FASTTEXT, MODEL_WORD2VEC
from backend.schemas.request_response import (
    CompareRequest,
    CompareResponse,
    ComparisonItem,
    SearchResultItem,
    UploadSearchResultItem,
)
from backend.services.model_loader import ModelNotLoadedError
from backend.utils.file_extractor import FileExtractionError, extract_text_from_file

router = APIRouter(prefix="/api", tags=["Model Comparison"])


def _compute_full_ranks(scores: np.ndarray) -> dict[int, int]:
    """Return 1-based rank for every document index based on descending scores."""
    sorted_indices = np.argsort(-scores, kind="mergesort")
    ranks: dict[int, int] = {}
    for rank, idx in enumerate(sorted_indices, start=1):
        ranks[int(idx)] = rank
    return ranks


def _higher_model(ft_rank: int, w2v_rank: int) -> str:
    if ft_rank < w2v_rank:
        return MODEL_FASTTEXT
    if w2v_rank < ft_rank:
        return MODEL_WORD2VEC
    return "tie"


@router.post("/compare", response_model=CompareResponse)
async def compare_models(request: Request) -> CompareResponse:
    content_type = request.headers.get("content-type", "").lower()
    uploaded_docs: list[dict[str, str]] = []

    if "multipart/form-data" in content_type:
        form = await request.form()
        query = str(form.get("query", "")).strip()
        try:
            top_k = int(form.get("top_k", 10))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Invalid top_k value.") from exc

        raw_files = form.getlist("files")
        upload_files = [f for f in raw_files if isinstance(f, UploadFile) or hasattr(f, "read")]
        if len(upload_files) > MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=400,
                detail=f"Maximum {MAX_UPLOAD_FILES} files can be uploaded at once.",
            )
        for upload in upload_files:
            filename = getattr(upload, "filename", None) or "untitled.txt"
            raw_bytes = await upload.read()
            try:
                text = extract_text_from_file(filename, raw_bytes)
            except FileExtractionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            uploaded_docs.append({"filename": filename, "text": text})
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc
        parsed = CompareRequest(**body)
        query = parsed.query
        top_k = parsed.top_k

    if not query:
        raise HTTPException(status_code=422, detail="Comparison query cannot be empty.")
    if top_k < 1 or top_k > 50:
        raise HTTPException(status_code=422, detail="top_k must be between 1 and 50.")

    doc_service = request.app.state.doc_service
    try:
        if uploaded_docs:
            ft_out = doc_service.search_uploaded_documents(
                query=query,
                documents=uploaded_docs,
                model_name=MODEL_FASTTEXT,
                top_k=len(uploaded_docs),
                record_history=False,
            )
            w2v_out = doc_service.search_uploaded_documents(
                query=query,
                documents=uploaded_docs,
                model_name=MODEL_WORD2VEC,
                top_k=len(uploaded_docs),
                record_history=False,
            )
            source = "uploaded"
        else:
            ft_out = doc_service.search_dataset(
                query=query,
                model_name=MODEL_FASTTEXT,
                top_k=top_k,
                record_history=False,
            )
            w2v_out = doc_service.search_dataset(
                query=query,
                model_name=MODEL_WORD2VEC,
                top_k=top_k,
                record_history=False,
            )
            source = "dataset"
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    ft_scores: np.ndarray = ft_out["scores"]
    w2v_scores: np.ndarray = w2v_out["scores"]
    ft_ranks = _compute_full_ranks(ft_scores)
    w2v_ranks = _compute_full_ranks(w2v_scores)

    warnings: list[str] = []
    for w in ft_out["warnings"]:
        warnings.append(f"FastText: {w}")
    for w in w2v_out["warnings"]:
        warnings.append(f"Word2Vec: {w}")

    comparison_items: list[ComparisonItem] = []

    if source == "uploaded":
        indices_to_compare = sorted(
            range(len(uploaded_docs)),
            key=lambda idx: min(ft_ranks[idx], w2v_ranks[idx]),
        )[:top_k]
        for idx in indices_to_compare:
            doc = uploaded_docs[idx]
            ft_s = float(ft_scores[idx])
            w2v_s = float(w2v_scores[idx])
            ft_r = ft_ranks[idx]
            w2v_r = w2v_ranks[idx]
            text = doc["text"]
            preview = " ".join(text.split())[:220] or "(Empty document)"
            comparison_items.append(
                ComparisonItem(
                    document_id=f"UPLOAD-{idx + 1}",
                    document_name=doc["filename"],
                    category="Uploaded Document",
                    preview_text=preview,
                    document_text=text,
                    fasttext_score=round(ft_s, 6),
                    fasttext_percentage=round(max(0.0, min(1.0, ft_s)) * 100.0, 2),
                    fasttext_rank=ft_r,
                    word2vec_score=round(w2v_s, 6),
                    word2vec_percentage=round(max(0.0, min(1.0, w2v_s)) * 100.0, 2),
                    word2vec_rank=w2v_r,
                    higher_ranked_by=_higher_model(ft_r, w2v_r),  # type: ignore[arg-type]
                )
            )
        ft_results = [UploadSearchResultItem(**item) for item in ft_out["results"][:top_k]]
        w2v_results = [UploadSearchResultItem(**item) for item in w2v_out["results"][:top_k]]
        total_compared = len(uploaded_docs)
    else:
        ft_top_indices = list(np.argsort(-ft_scores, kind="mergesort")[:top_k])
        w2v_top_indices = list(np.argsort(-w2v_scores, kind="mergesort")[:top_k])
        merged_indices: list[int] = []
        seen: set[int] = set()
        for idx in ft_top_indices + w2v_top_indices:
            i = int(idx)
            if i not in seen:
                seen.add(i)
                merged_indices.append(i)

        merged_indices.sort(key=lambda i: (min(ft_ranks[i], w2v_ranks[i]), ft_ranks[i] + w2v_ranks[i]))

        for idx in merged_indices:
            rec: dict[str, Any] = doc_service.records[idx]
            ft_s = float(ft_scores[idx])
            w2v_s = float(w2v_scores[idx])
            ft_r = ft_ranks[idx]
            w2v_r = w2v_ranks[idx]
            comparison_items.append(
                ComparisonItem(
                    document_id=rec["document_id"],
                    document_name=f"{rec['document_id']} — {rec['title']}",
                    category=rec["category"],
                    preview_text=rec["preview_text"],
                    document_text=rec["document_text"],
                    fasttext_score=round(ft_s, 6),
                    fasttext_percentage=round(max(0.0, min(1.0, ft_s)) * 100.0, 2),
                    fasttext_rank=ft_r,
                    word2vec_score=round(w2v_s, 6),
                    word2vec_percentage=round(max(0.0, min(1.0, w2v_s)) * 100.0, 2),
                    word2vec_rank=w2v_r,
                    higher_ranked_by=_higher_model(ft_r, w2v_r),  # type: ignore[arg-type]
                )
            )
        ft_results = [SearchResultItem(**item) for item in ft_out["results"]]
        w2v_results = [SearchResultItem(**item) for item in w2v_out["results"]]
        total_compared = len(doc_service.records)

    doc_service.add_history(
        query=query,
        selected_model="fasttext vs word2vec",
        top_k=top_k,
        result_count=len(comparison_items),
        source="comparison",
    )

    return CompareResponse(
        query=query,
        source=source,  # type: ignore[arg-type]
        top_k=top_k,
        total_documents_compared=total_compared,
        warnings=warnings,
        fasttext_results=ft_results,
        word2vec_results=w2v_results,
        comparison=comparison_items,
    )
