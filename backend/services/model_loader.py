"""Model loading and registry service for FastText and Word2Vec."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gensim.models import FastText, Word2Vec

from backend.config import (
    FASTTEXT_MODEL_PATH,
    MODEL_FASTTEXT,
    MODEL_WORD2VEC,
    WORD2VEC_MODEL_PATH,
)

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when a requested model is unavailable or failed to load."""


@dataclass
class LoadedModelState:
    model_id: str
    display_name: str
    description: str
    preprocessing_summary: str
    model: Any | None = None
    loaded: bool = False
    error: str | None = None
    embedding_dimension: int | None = None
    vocabulary_size: int | None = None


def load_fasttext_model(model_path: str | Path = FASTTEXT_MODEL_PATH) -> FastText:
    """Load the pre-trained Gensim FastText model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"FastText model file not found at '{path}'.")
    logger.info("Loading FastText model from %s", path)
    return FastText.load(str(path))


def load_word2vec_model(model_path: str | Path = WORD2VEC_MODEL_PATH) -> Word2Vec:
    """Load the trained Gensim Word2Vec model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Word2Vec model file not found at '{path}'.")
    logger.info("Loading Word2Vec model from %s", path)
    return Word2Vec.load(str(path))


class ModelRegistry:
    """Central registry holding loaded models and failure states."""

    def __init__(self) -> None:
        self.states: dict[str, LoadedModelState] = {
            MODEL_FASTTEXT: LoadedModelState(
                model_id=MODEL_FASTTEXT,
                display_name="FastText",
                description=(
                    "Subword-aware Skip-gram FastText model (min_n=3, max_n=6, "
                    "100d) trained on 40,000 dataset documents. Handles typos and "
                    "unseen words via character n-grams."
                ),
                preprocessing_summary="Lowercase whitespace tokenization (str.lower().split())",
            ),
            MODEL_WORD2VEC: LoadedModelState(
                model_id=MODEL_WORD2VEC,
                display_name="Word2Vec",
                description=(
                    "Skip-gram Word2Vec model (window=5, min_count=2, 100d) trained "
                    "on NLTK-preprocessed and lemmatized word tokens across 50,000 "
                    "dataset documents."
                ),
                preprocessing_summary=(
                    "12-step NLTK pipeline: lowercase, HTML/URL/email/digit/punctuation "
                    "removal, word_tokenize, stopword removal, WordNet lemmatization"
                ),
            ),
        }

    def load_all(
        self,
        fasttext_path: str | Path = FASTTEXT_MODEL_PATH,
        word2vec_path: str | Path = WORD2VEC_MODEL_PATH,
    ) -> None:
        """Attempt to load both models at startup without failing silently."""
        self._load_single(MODEL_FASTTEXT, lambda: load_fasttext_model(fasttext_path))
        self._load_single(MODEL_WORD2VEC, lambda: load_word2vec_model(word2vec_path))

    def _load_single(self, model_id: str, loader_fn: Any) -> None:
        state = self.states[model_id]
        try:
            model = loader_fn()
            state.model = model
            state.loaded = True
            state.error = None
            state.embedding_dimension = int(model.vector_size)
            state.vocabulary_size = int(len(model.wv))
            logger.info(
                "Loaded %s successfully (dim=%s, vocab=%s)",
                state.display_name,
                state.embedding_dimension,
                state.vocabulary_size,
            )
        except Exception as exc:
            state.model = None
            state.loaded = False
            state.error = str(exc)
            state.embedding_dimension = None
            state.vocabulary_size = None
            logger.exception("Failed to load %s model: %s", state.display_name, exc)

    def get_model(self, model_name: str) -> Any:
        """Return the requested loaded model or raise ModelNotLoadedError."""
        key = model_name.lower()
        if key not in self.states:
            raise ValueError(f"Unsupported model '{model_name}'. Choose 'fasttext' or 'word2vec'.")
        state = self.states[key]
        if not state.loaded or state.model is None:
            reason = state.error or "Model was not loaded at startup."
            raise ModelNotLoadedError(
                f"{state.display_name} model is not loaded: {reason}"
            )
        return state.model

    def get_state(self, model_name: str) -> LoadedModelState:
        key = model_name.lower()
        if key not in self.states:
            raise ValueError(f"Unsupported model '{model_name}'.")
        return self.states[key]
