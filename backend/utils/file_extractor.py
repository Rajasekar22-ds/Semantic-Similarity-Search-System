"""Text extraction utilities for TXT, PDF, DOCX, and CSV uploads."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from docx import Document
from pypdf import PdfReader

from backend.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_FILE_SIZE_BYTES


class FileExtractionError(ValueError):
    """Raised when an uploaded file is unsupported, oversized, or unreadable."""


def _decode_bytes(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def extract_text_from_file(filename: str, raw_bytes: bytes) -> str:
    """Extract plain text from an uploaded TXT, PDF, DOCX, or CSV file.

    Args:
        filename: Original filename including extension.
        raw_bytes: Raw file payload in memory.

    Returns:
        Extracted text string (may be empty if the document contains no text).

    Raises:
        FileExtractionError: If extension is unsupported, file exceeds max size,
            or parsing fails.
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise FileExtractionError(
            f"Unsupported file format '{ext or 'unknown'}' for '{filename}'. "
            f"Supported formats: {supported}."
        )

    if len(raw_bytes) > MAX_UPLOAD_FILE_SIZE_BYTES:
        max_mb = MAX_UPLOAD_FILE_SIZE_BYTES // (1024 * 1024)
        raise FileExtractionError(
            f"File '{filename}' exceeds the maximum allowed size of {max_mb} MB."
        )

    if len(raw_bytes) == 0:
        return ""

    try:
        if ext == ".txt":
            return _decode_bytes(raw_bytes).strip()

        if ext == ".pdf":
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
            return "\n".join(p for p in pages if p).strip()

        if ext == ".docx":
            doc = Document(io.BytesIO(raw_bytes))
            parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        parts.append(" ".join(cells))
            return "\n".join(parts).strip()

        if ext == ".csv":
            text_stream = io.StringIO(_decode_bytes(raw_bytes))
            try:
                df = pd.read_csv(text_stream)
            except pd.errors.EmptyDataError:
                return ""
            if df.empty:
                return ""
            rows = df.fillna("").astype(str).apply(
                lambda row: " ".join(val.strip() for val in row if val.strip()),
                axis=1,
            )
            return "\n".join(line for line in rows.tolist() if line).strip()

    except FileExtractionError:
        raise
    except Exception as exc:
        raise FileExtractionError(
            f"Failed to extract text from '{filename}': {exc}"
        ) from exc

    raise FileExtractionError(f"Unsupported file format '{ext}'.")
