"""Cosine similarity calculation and document ranking utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def calculate_cosine_similarity(
    query_vector: np.ndarray,
    document_embeddings: np.ndarray,
) -> np.ndarray:
    """Calculate cosine similarity between one query vector and N document vectors.

    Handles zero vectors and invalid dimensions safely without division by zero.
    """
    if document_embeddings.size == 0:
        return np.zeros((0,), dtype=np.float32)

    q = np.asarray(query_vector, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    elif q.ndim != 2 or q.shape[0] != 1:
        raise ValueError(f"Expected query_vector shape (1, D) or (D,), got {q.shape}.")

    docs = np.asarray(document_embeddings, dtype=np.float32)
    if docs.ndim != 2:
        raise ValueError(f"Expected 2D document_embeddings matrix, got shape {docs.shape}.")

    if q.shape[1] != docs.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch: query has dim={q.shape[1]}, "
            f"documents have dim={docs.shape[1]}."
        )

    if not np.all(np.isfinite(q)) or float(np.linalg.norm(q)) == 0.0:
        return np.zeros((docs.shape[0],), dtype=np.float32)

    doc_norms = np.linalg.norm(docs, axis=1)
    valid_mask = np.isfinite(docs).all(axis=1) & (doc_norms > 0.0)

    scores = np.zeros((docs.shape[0],), dtype=np.float32)
    if np.any(valid_mask):
        sims = cosine_similarity(q, docs[valid_mask])[0]
        scores[valid_mask] = np.clip(sims, -1.0, 1.0).astype(np.float32)

    return scores


def rank_documents(
    scores: np.ndarray,
    items: list[dict[str, Any]],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Sort documents by similarity score descending and attach 1-based rank."""
    if len(scores) != len(items):
        raise ValueError(
            f"Length mismatch: {len(scores)} similarity scores vs {len(items)} items."
        )

    if len(items) == 0:
        return []

    # Negate scores with mergesort for deterministic descending ordering
    sorted_indices = np.argsort(-scores, kind="mergesort")
    if top_k is not None:
        sorted_indices = sorted_indices[: max(0, int(top_k))]

    ranked: list[dict[str, Any]] = []
    for rank_idx, doc_idx in enumerate(sorted_indices, start=1):
        score = float(scores[doc_idx])
        percentage = round(max(0.0, min(1.0, score)) * 100.0, 2)
        entry = dict(items[int(doc_idx)])
        entry["rank"] = rank_idx
        entry["similarity_score"] = round(score, 6)
        entry["similarity_percentage"] = percentage
        ranked.append(entry)

    return ranked
