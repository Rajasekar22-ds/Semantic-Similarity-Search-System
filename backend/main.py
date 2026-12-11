"""FastAPI entry point for the Semantic Similarity Search System."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import comparison, history, models, search, upload
from backend.config import (
    DATASET_PATH,
    FASTTEXT_MODEL_PATH,
    FRONTEND_DIR,
    WORD2VEC_MODEL_PATH,
)
from backend.services.document_service import DocumentService
from backend.services.model_loader import ModelRegistry
from backend.services.preprocessing import ensure_nltk_resources

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    fasttext_path: Path = FASTTEXT_MODEL_PATH,
    word2vec_path: Path = WORD2VEC_MODEL_PATH,
    dataset_path: Path = DATASET_PATH,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info("Initializing NLTK resources, models, and dataset...")
        try:
            ensure_nltk_resources()
        except Exception as exc:
            logger.warning("Could not pre-verify NLTK resources: %s", exc)

        registry = ModelRegistry()
        registry.load_all(fasttext_path=fasttext_path, word2vec_path=word2vec_path)

        doc_service = DocumentService(registry)
        try:
            doc_service.initialize(dataset_path=dataset_path)
        except Exception as exc:
            logger.exception("Dataset initialization error: %s", exc)

        application.state.registry = registry
        application.state.doc_service = doc_service
        yield
        logger.info("Shutting down Semantic Similarity Search System.")

    application = FastAPI(
        title="Semantic Similarity Search System",
        description=(
            "Semantic similarity search across 50,000 documents and newly uploaded "
            "unseen documents using trained FastText and Word2Vec models."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(models.router)
    application.include_router(search.router)
    application.include_router(upload.router)
    application.include_router(comparison.router)
    application.include_router(history.router)

    if FRONTEND_DIR.exists():
        css_dir = FRONTEND_DIR / "css"
        js_dir = FRONTEND_DIR / "js"
        if css_dir.exists():
            application.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
        if js_dir.exists():
            application.mount("/js", StaticFiles(directory=str(js_dir)), name="js")

        @application.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(str(FRONTEND_DIR / "index.html"))

        @application.get("/{page_name}.html", include_in_schema=False)
        def serve_html_page(page_name: str) -> FileResponse:
            candidate = (FRONTEND_DIR / f"{page_name}.html").resolve()
            if (
                candidate.parent == FRONTEND_DIR.resolve()
                and candidate.exists()
                and candidate.is_file()
            ):
                return FileResponse(str(candidate))
            return FileResponse(str(FRONTEND_DIR / "index.html"))

    return application


app = create_app()
