"""Embedding generation functions for FastText and Word2Vec."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from backend.config import MODEL_FASTTEXT, MODEL_WORD2VEC
from backend.services.preprocessing import (
    tokenize_for_fasttext,
    tokenize_for_word2vec,
)


@dataclass
class EmbeddingResult:
    vector: np.ndarray
    token_count: int
    used_tokens: int
    oov_tokens: list[str] = field(default_factory=list)
    is_zero: bool = False
    warning: str | None = None


def generate_fasttext_embedding(
    text_or_tokens: str | Iterable[str] | None,
    model: Any,
) -> EmbeddingResult:
    """Generate a pooled FastText document/query vector using mean word embeddings."""
    if isinstance(text_or_tokens, str) or text_or_tokens is None:
        tokens = tokenize_for_fasttext(text_or_tokens)
    else:
        tokens = [str(t).strip().lower() for t in text_or_tokens if str(t).strip()]

    dim = int(model.vector_size)
    if not tokens:
        return EmbeddingResult(
            vector=np.zeros(dim, dtype=np.float32),
            token_count=0,
            used_tokens=0,
            is_zero=True,
            warning="Document or query contains no usable tokens.",
        )

    vectors: list[np.ndarray] = []
    oov_tokens: list[str] = []
    for word in tokens:
        if word not in model.wv.key_to_index:
            oov_tokens.append(word)
        try:
            vec = np.asarray(model.wv[word], dtype=np.float32)
            if vec.shape == (dim,) and np.all(np.isfinite(vec)):
                vectors.append(vec)
        except KeyError:
            continue

    if not vectors:
        return EmbeddingResult(
            vector=np.zeros(dim, dtype=np.float32),
            token_count=len(tokens),
            used_tokens=0,
            oov_tokens=list(dict.fromkeys(oov_tokens)),
            is_zero=True,
            warning="No tokens could be embedded by FastText.",
        )

    mean_vec = np.mean(vectors, axis=0).astype(np.float32)
    is_zero = float(np.linalg.norm(mean_vec)) == 0.0
    warning = (
        "Generated zero-norm embedding; similarity scores will be 0."
        if is_zero
        else None
    )
    return EmbeddingResult(
        vector=mean_vec,
        token_count=len(tokens),
        used_tokens=len(vectors),
        oov_tokens=list(dict.fromkeys(oov_tokens)),
        is_zero=is_zero,
        warning=warning,
    )


def generate_word2vec_embedding(
    text_or_tokens: str | Iterable[str] | None,
    model: Any,
) -> EmbeddingResult:
    """Generate a pooled Word2Vec document/query vector with OOV handling."""
    if isinstance(text_or_tokens, str) or text_or_tokens is None:
        tokens = tokenize_for_word2vec(text_or_tokens)
    else:
        tokens = [str(t).strip().lower() for t in text_or_tokens if str(t).strip()]

    dim = int(model.vector_size)
    if not tokens:
        return EmbeddingResult(
            vector=np.zeros(dim, dtype=np.float32),
            token_count=0,
            used_tokens=0,
            is_zero=True,
            warning="No meaningful tokens remained after preprocessing.",
        )

    vectors: list[np.ndarray] = []
    oov_tokens: list[str] = []
    for word in tokens:
        if word in model.wv:
            vec = np.asarray(model.wv[word], dtype=np.float32)
            if vec.shape == (dim,) and np.all(np.isfinite(vec)):
                vectors.append(vec)
        else:
            oov_tokens.append(word)

    unique_oov = list(dict.fromkeys(oov_tokens))
    if not vectors:
        return EmbeddingResult(
            vector=np.zeros(dim, dtype=np.float32),
            token_count=len(tokens),
            used_tokens=0,
            oov_tokens=unique_oov,
            is_zero=True,
            warning=(
                "All tokens are out-of-vocabulary for Word2Vec "
                f"({', '.join(unique_oov[:5])}{'...' if len(unique_oov) > 5 else ''})."
            ),
        )

    mean_vec = np.mean(vectors, axis=0).astype(np.float32)
    is_zero = float(np.linalg.norm(mean_vec)) == 0.0
    warning = None
    if is_zero:
        warning = "Generated zero-norm Word2Vec embedding."
    elif unique_oov:
        warning = (
            f"Ignored {len(unique_oov)} out-of-vocabulary token(s) in Word2Vec."
        )

    return EmbeddingResult(
        vector=mean_vec,
        token_count=len(tokens),
        used_tokens=len(vectors),
        oov_tokens=unique_oov,
        is_zero=is_zero,
        warning=warning,
    )


def generate_document_embeddings(
    texts: list[str],
    model: Any,
    model_name: str,
) -> tuple[np.ndarray, list[EmbeddingResult]]:
    """Generate an (N, dim) embedding matrix and per-document diagnostics."""
    dim = int(model.vector_size)
    if not texts:
        return np.zeros((0, dim), dtype=np.float32), []

    key = model_name.lower()
    if key == MODEL_FASTTEXT:
        results = [generate_fasttext_embedding(t, model) for t in texts]
    elif key == MODEL_WORD2VEC:
        results = [generate_word2vec_embedding(t, model) for t in texts]
    else:
        raise ValueError(f"Unsupported model '{model_name}'.")

    matrix = np.vstack([res.vector for res in results]).astype(np.float32)
    return matrix, results
