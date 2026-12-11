"""Text preprocessing utilities matching the original Colab notebook pipeline."""

from __future__ import annotations

import logging
import re
import string
from typing import List

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

logger = logging.getLogger(__name__)

_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]

_stop_words: set[str] | None = None
_lemmatizer: WordNetLemmatizer | None = None


def ensure_nltk_resources() -> None:
    """Ensure required NLTK corpora and tokenizers are available locally."""
    for resource_path, package_name in _NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            logger.info("Downloading missing NLTK resource: %s", package_name)
            nltk.download(package_name, quiet=True)


def _get_nlp_tools() -> tuple[set[str], WordNetLemmatizer]:
    global _stop_words, _lemmatizer
    if _stop_words is None or _lemmatizer is None:
        ensure_nltk_resources()
        _stop_words = set(stopwords.words("english"))
        _lemmatizer = WordNetLemmatizer()
    return _stop_words, _lemmatizer


def combine_document_fields(data: pd.DataFrame) -> pd.DataFrame:
    """Combine title, content, and keyword columns into `combined_text`."""
    title_col = "titile" if "titile" in data.columns else "title"
    data = data.copy()
    data["combined_text"] = (
        data[title_col].fillna("").astype(str)
        + " "
        + data["content"].fillna("").astype(str)
        + " "
        + data["keyword"].fillna("").astype(str)
    )
    return data


def preprocess_text(text: str | None) -> str:
    """Apply the exact 12-step NLTK preprocessing pipeline from the notebook."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    text = str(text)
    if not text.strip():
        return ""

    stop_words, lemmatizer = _get_nlp_tools()

    # 1. Convert text into lowercase
    text = text.lower()

    # 2. Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # 3. Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # 4. Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # 5. Remove numbers
    text = re.sub(r"\d+", "", text)

    # 6. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 7. Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    # 8. Tokenization
    tokens = word_tokenize(text)

    # 9. Stopword removal
    tokens = [word for word in tokens if word not in stop_words]

    # 10. Remove short tokens
    tokens = [word for word in tokens if len(word) > 1]

    # 11. Lemmatization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    # 12. Join tokens
    return " ".join(tokens)


def tokenize_for_word2vec(text: str | None) -> List[str]:
    """Preprocess text and return word tokens for Word2Vec embedding generation."""
    processed = preprocess_text(text)
    return processed.split() if processed else []


def tokenize_for_fasttext(text: str | None) -> List[str]:
    """Tokenize text using the exact FastText notebook rule (`str(text).lower().split()`)."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    cleaned = str(text).strip()
    if not cleaned:
        return []
    return cleaned.lower().split()
