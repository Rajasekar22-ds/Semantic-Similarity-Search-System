"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ModelName = Literal["fasttext", "word2vec"]


class HealthResponse(BaseModel):
    status: str
    models_loaded: dict[str, bool]
    total_documents: int
    session_searches: int


class ModelInfo(BaseModel):
    id: ModelName
    name: str
    description: str
    embedding_dimension: int | None
    vocabulary_size: int | None
    status: Literal["Loaded", "Not Loaded"]
    error: str | None = None
    preprocessing_summary: str


class ModelsListResponse(BaseModel):
    models: list[ModelInfo]
    active_default_model: ModelName


class DocumentsSummaryResponse(BaseModel):
    total_documents: int
    categories: dict[str, int]
    columns: list[str]
    fasttext_embeddings_ready: bool
    word2vec_embeddings_ready: bool
    sample_documents: list[dict[str, str]]


class SearchRequest(BaseModel):
    query: str = Field(..., description="Plain English search query.")
    model_name: ModelName = Field(default="fasttext", description="Embedding model to use.")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of top results to return.")

    @field_validator("query")
    @classmethod
    def validate_query_not_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Search query cannot be empty.")
        return value.strip()


class SearchResultItem(BaseModel):
    rank: int
    document_id: str
    title: str
    category: str
    keywords: str
    document_text: str
    preview_text: str
    similarity_score: float
    similarity_percentage: float
    selected_model: ModelName


class SearchResponse(BaseModel):
    query: str
    processed_query: str
    selected_model: ModelName
    top_k: int
    total_searched: int
    warnings: list[str] = Field(default_factory=list)
    results: list[SearchResultItem]


class UploadSearchResultItem(BaseModel):
    rank: int
    document_name: str
    extracted_text: str
    preview_text: str
    similarity_score: float
    similarity_percentage: float
    selected_model: ModelName
    token_count: int
    oov_tokens: list[str] = Field(default_factory=list)
    warning: str | None = None


class UploadSearchResponse(BaseModel):
    query: str
    processed_query: str
    selected_model: ModelName
    top_k: int
    total_uploaded: int
    warnings: list[str] = Field(default_factory=list)
    results: list[UploadSearchResultItem]


class CompareRequest(BaseModel):
    query: str = Field(..., description="Plain English query to compare across models.")
    top_k: int = Field(default=10, ge=1, le=50)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Comparison query cannot be empty.")
        return value.strip()


class ComparisonItem(BaseModel):
    document_id: str
    document_name: str
    category: str
    preview_text: str
    document_text: str
    fasttext_score: float
    fasttext_percentage: float
    fasttext_rank: int
    word2vec_score: float
    word2vec_percentage: float
    word2vec_rank: int
    higher_ranked_by: Literal["fasttext", "word2vec", "tie"]


class CompareResponse(BaseModel):
    query: str
    source: Literal["dataset", "uploaded"]
    top_k: int
    total_documents_compared: int
    warnings: list[str] = Field(default_factory=list)
    fasttext_results: list[SearchResultItem | UploadSearchResultItem]
    word2vec_results: list[SearchResultItem | UploadSearchResultItem]
    comparison: list[ComparisonItem]


class SearchHistoryEntry(BaseModel):
    id: str
    query: str
    selected_model: str
    timestamp: str
    top_k: int
    result_count: int
    source: Literal["dataset", "uploaded", "comparison"]


class HistoryListResponse(BaseModel):
    total_searches: int
    history: list[SearchHistoryEntry]


class ClearHistoryResponse(BaseModel):
    message: str
    cleared_count: int
