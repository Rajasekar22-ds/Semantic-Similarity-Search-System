"""Health, model metadata, and dataset information endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.config import MODEL_FASTTEXT, MODEL_WORD2VEC
from backend.schemas.request_response import (
    DocumentsSummaryResponse,
    HealthResponse,
    ModelInfo,
    ModelsListResponse,
)

router = APIRouter(prefix="/api", tags=["System & Models"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    registry = request.app.state.registry
    doc_service = request.app.state.doc_service
    models_loaded = {
        MODEL_FASTTEXT: registry.get_state(MODEL_FASTTEXT).loaded,
        MODEL_WORD2VEC: registry.get_state(MODEL_WORD2VEC).loaded,
    }
    status = "healthy" if all(models_loaded.values()) else "degraded"
    return HealthResponse(
        status=status,
        models_loaded=models_loaded,
        total_documents=len(doc_service.records),
        session_searches=doc_service.session_search_count,
    )


@router.get("/models", response_model=ModelsListResponse)
def list_models(request: Request) -> ModelsListResponse:
    registry = request.app.state.registry
    models: list[ModelInfo] = []
    for model_id in (MODEL_FASTTEXT, MODEL_WORD2VEC):
        st = registry.get_state(model_id)
        models.append(
            ModelInfo(
                id=model_id,  # type: ignore[arg-type]
                name=st.display_name,
                description=st.description,
                embedding_dimension=st.embedding_dimension,
                vocabulary_size=st.vocabulary_size,
                status="Loaded" if st.loaded else "Not Loaded",
                error=st.error,
                preprocessing_summary=st.preprocessing_summary,
            )
        )
    default_model = (
        MODEL_FASTTEXT if registry.get_state(MODEL_FASTTEXT).loaded else MODEL_WORD2VEC
    )
    return ModelsListResponse(
        models=models,
        active_default_model=default_model,  # type: ignore[arg-type]
    )


@router.get("/documents", response_model=DocumentsSummaryResponse)
def get_documents_info(request: Request) -> DocumentsSummaryResponse:
    doc_service = request.app.state.doc_service
    samples = [
        {
            "document_id": rec["document_id"],
            "title": rec["title"],
            "category": rec["category"],
            "preview": rec["preview_text"],
        }
        for rec in doc_service.records[:5]
    ]
    return DocumentsSummaryResponse(
        total_documents=len(doc_service.records),
        categories=doc_service.categories,
        columns=list(doc_service.df.columns) if not doc_service.df.empty else [],
        fasttext_embeddings_ready=doc_service.embeddings[MODEL_FASTTEXT] is not None,
        word2vec_embeddings_ready=doc_service.embeddings[MODEL_WORD2VEC] is not None,
        sample_documents=samples,
    )
