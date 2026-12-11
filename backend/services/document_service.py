"""Dataset loading, embedding alignment, search execution, and session history."""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.config import (
    DATASET_PATH,
    FASTTEXT_TEST_DATA_PATH,
    FASTTEXT_TEST_EMBEDDINGS_PATH,
    FASTTEXT_TRAIN_EMBEDDINGS_PATH,
    MODEL_FASTTEXT,
    MODEL_WORD2VEC,
    RANDOM_STATE,
    TEST_SPLIT_SIZE,
    WORD2VEC_EMBEDDINGS_PATH,
)
from backend.schemas.request_response import SearchHistoryEntry
from backend.services.embedding_service import (
    generate_document_embeddings,
    generate_fasttext_embedding,
    generate_word2vec_embedding,
)
from backend.services.model_loader import ModelRegistry
from backend.services.preprocessing import preprocess_text
from backend.services.similarity_service import (
    calculate_cosine_similarity,
    rank_documents,
)

logger = logging.getLogger(__name__)


def _make_preview(text: str, max_len: int = 240) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


class DocumentService:
    """Manages the 50,000-document corpus, aligned embeddings, and session history."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self.df: pd.DataFrame = pd.DataFrame()
        self.records: list[dict[str, Any]] = []
        self.categories: dict[str, int] = {}
        self.embeddings: dict[str, np.ndarray | None] = {
            MODEL_FASTTEXT: None,
            MODEL_WORD2VEC: None,
        }
        self._history: list[SearchHistoryEntry] = []
        self._history_lock = threading.Lock()

    def initialize(self, dataset_path: str | Path = DATASET_PATH) -> None:
        """Load dataset and align precomputed FastText and Word2Vec embeddings."""
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found at '{path}'.")

        logger.info("Loading dataset from %s", path)
        self.df = pd.read_csv(path)
        title_col = "titile" if "titile" in self.df.columns else "title"
        cat_col = "catagory" if "catagory" in self.df.columns else "category"

        self.categories = (
            self.df[cat_col].fillna("Uncategorized").value_counts().to_dict()
            if cat_col in self.df.columns
            else {}
        )

        self.records = []
        for row in self.df.itertuples(index=False):
            doc_id = str(getattr(row, "document_id", ""))
            category = str(getattr(row, cat_col, ""))
            title = str(getattr(row, title_col, ""))
            content = str(getattr(row, "content", ""))
            keywords = str(getattr(row, "keyword", ""))
            full_text = f"{title}\n\n{content}\n\nKeywords: {keywords}".strip()
            self.records.append(
                {
                    "document_id": doc_id,
                    "title": title,
                    "category": category,
                    "keywords": keywords,
                    "document_text": full_text,
                    "preview_text": _make_preview(content or full_text),
                }
            )

        self._load_word2vec_embeddings()
        self._load_fasttext_embeddings()

    def _load_word2vec_embeddings(self) -> None:
        state = self.registry.get_state(MODEL_WORD2VEC)
        if not state.loaded or state.model is None:
            logger.warning("Skipping Word2Vec embeddings: Word2Vec model is not loaded.")
            return

        if not WORD2VEC_EMBEDDINGS_PATH.exists():
            logger.warning("Word2Vec embeddings file not found at %s", WORD2VEC_EMBEDDINGS_PATH)
            return

        arr = np.load(WORD2VEC_EMBEDDINGS_PATH)
        expected_shape = (len(self.df), state.embedding_dimension)
        if arr.shape != expected_shape:
            logger.error(
                "Word2Vec embeddings shape %s does not match expected %s",
                arr.shape,
                expected_shape,
            )
            return

        self.embeddings[MODEL_WORD2VEC] = np.asarray(arr, dtype=np.float32)
        logger.info("Word2Vec embeddings loaded and aligned: shape=%s", arr.shape)

    def _load_fasttext_embeddings(self) -> None:
        state = self.registry.get_state(MODEL_FASTTEXT)
        if not state.loaded or state.model is None:
            logger.warning("Skipping FastText embeddings: FastText model is not loaded.")
            return

        if not FASTTEXT_TRAIN_EMBEDDINGS_PATH.exists() or not FASTTEXT_TEST_EMBEDDINGS_PATH.exists():
            logger.warning("FastText train/test embedding files are missing.")
            return

        train_emb = np.load(FASTTEXT_TRAIN_EMBEDDINGS_PATH)
        test_emb = np.load(FASTTEXT_TEST_EMBEDDINGS_PATH)

        indices = np.arange(len(self.df))
        train_idx, test_idx = train_test_split(
            indices, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_STATE
        )

        if train_emb.shape != (len(train_idx), state.embedding_dimension) or test_emb.shape != (
            len(test_idx),
            state.embedding_dimension,
        ):
            logger.error(
                "FastText split embedding shapes (%s, %s) do not match dataset split (%d, %d).",
                train_emb.shape,
                test_emb.shape,
                len(train_idx),
                len(test_idx),
            )
            return

        # Optional sanity check against fasttext_test_data.pkl if present
        if FASTTEXT_TEST_DATA_PATH.exists():
            try:
                test_df = pd.read_pickle(FASTTEXT_TEST_DATA_PATH)
                if len(test_df) == len(test_idx):
                    first_csv_id = self.records[int(test_idx[0])]["document_id"]
                    first_pkl_id = str(test_df.iloc[0]["document_id"])
                    if first_csv_id != first_pkl_id:
                        logger.error(
                            "FastText split alignment mismatch: %s != %s",
                            first_csv_id,
                            first_pkl_id,
                        )
                        return
            except Exception as exc:
                logger.warning("Could not verify fasttext_test_data.pkl alignment: %s", exc)

        aligned = np.zeros((len(self.df), state.embedding_dimension), dtype=np.float32)
        aligned[train_idx] = train_emb.astype(np.float32)
        aligned[test_idx] = test_emb.astype(np.float32)
        self.embeddings[MODEL_FASTTEXT] = aligned
        logger.info("FastText embeddings aligned to 50,000 dataset rows: shape=%s", aligned.shape)

    def get_embedding_matrix(self, model_name: str) -> np.ndarray:
        """Return the aligned (N, D) embedding matrix for the requested model."""
        # Validate model is actually loaded first (raises ModelNotLoadedError if not)
        self.registry.get_model(model_name)
        matrix = self.embeddings.get(model_name)
        if matrix is None:
            raise RuntimeError(
                f"Precomputed embeddings for '{model_name}' are not available or misaligned."
            )
        return matrix

    def embed_query(self, query: str, model_name: str) -> tuple[Any, str]:
        """Generate a query embedding using the selected model."""
        model = self.registry.get_model(model_name)
        if model_name == MODEL_FASTTEXT:
            emb_res = generate_fasttext_embedding(query, model)
            processed_q = " ".join(str(query).lower().split())
        elif model_name == MODEL_WORD2VEC:
            emb_res = generate_word2vec_embedding(query, model)
            processed_q = preprocess_text(query)
        else:
            raise ValueError(f"Unsupported model '{model_name}'.")
        return emb_res, processed_q

    def search_dataset(
        self,
        query: str,
        model_name: str,
        top_k: int = 10,
        record_history: bool = True,
    ) -> dict[str, Any]:
        """Search the existing dataset using the selected model."""
        matrix = self.get_embedding_matrix(model_name)
        emb_res, processed_q = self.embed_query(query, model_name)

        warnings: list[str] = []
        if emb_res.warning:
            warnings.append(emb_res.warning)

        scores = calculate_cosine_similarity(emb_res.vector, matrix)
        ranked = rank_documents(scores, self.records, top_k=top_k)
        for item in ranked:
            item["selected_model"] = model_name

        if record_history:
            self.add_history(
                query=query,
                selected_model=model_name,
                top_k=top_k,
                result_count=len(ranked),
                source="dataset",
            )

        return {
            "query": query,
            "processed_query": processed_q,
            "selected_model": model_name,
            "top_k": top_k,
            "total_searched": len(self.records),
            "warnings": warnings,
            "results": ranked,
            "scores": scores,
        }

    def search_uploaded_documents(
        self,
        query: str,
        documents: list[dict[str, str]],
        model_name: str,
        top_k: int = 10,
        record_history: bool = True,
    ) -> dict[str, Any]:
        """Dynamically embed and rank newly uploaded unseen documents."""
        model = self.registry.get_model(model_name)
        emb_res, processed_q = self.embed_query(query, model_name)

        warnings: list[str] = []
        if emb_res.warning:
            warnings.append(f"Query: {emb_res.warning}")

        texts = [doc["text"] for doc in documents]
        doc_matrix, doc_meta_list = generate_document_embeddings(texts, model, model_name)
        scores = calculate_cosine_similarity(emb_res.vector, doc_matrix)

        items: list[dict[str, Any]] = []
        for idx, doc in enumerate(documents):
            meta = doc_meta_list[idx]
            doc_warning = meta.warning
            if meta.is_zero and not doc["text"].strip():
                doc_warning = "Document is empty or contains no extractable text."
            items.append(
                {
                    "document_name": doc["filename"],
                    "extracted_text": doc["text"],
                    "preview_text": _make_preview(doc["text"]) if doc["text"].strip() else "(Empty document)",
                    "selected_model": model_name,
                    "token_count": meta.token_count,
                    "oov_tokens": meta.oov_tokens[:20],
                    "warning": doc_warning,
                }
            )

        ranked = rank_documents(scores, items, top_k=min(top_k, len(items)))

        if record_history:
            self.add_history(
                query=query,
                selected_model=model_name,
                top_k=top_k,
                result_count=len(ranked),
                source="uploaded",
            )

        return {
            "query": query,
            "processed_query": processed_q,
            "selected_model": model_name,
            "top_k": top_k,
            "total_uploaded": len(documents),
            "warnings": warnings,
            "results": ranked,
            "scores": scores,
        }

    def add_history(
        self,
        query: str,
        selected_model: str,
        top_k: int,
        result_count: int,
        source: str = "dataset",
    ) -> SearchHistoryEntry:
        entry = SearchHistoryEntry(
            id=str(uuid.uuid4())[:8],
            query=query,
            selected_model=selected_model,
            timestamp=datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S"),
            top_k=top_k,
            result_count=result_count,
            source=source,  # type: ignore[arg-type]
        )
        with self._history_lock:
            self._history.insert(0, entry)
        return entry

    def get_history(self) -> list[SearchHistoryEntry]:
        with self._history_lock:
            return list(self._history)

    def clear_history(self) -> int:
        with self._history_lock:
            count = len(self._history)
            self._history.clear()
            return count

    @property
    def session_search_count(self) -> int:
        with self._history_lock:
            return len(self._history)
