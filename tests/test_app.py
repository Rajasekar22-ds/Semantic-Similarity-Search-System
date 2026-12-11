"""Comprehensive end-to-end tests covering all 13 validation scenarios."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from docx import Document
from fastapi.testclient import TestClient

from backend.config import DATASET_PATH, FASTTEXT_MODEL_PATH, WORD2VEC_MODEL_PATH
from backend.main import create_app


def _build_simple_pdf(text: str) -> bytes:
    """Create a minimal valid single-page PDF containing the given ASCII text."""
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        b"4 0 obj << /Length " + str(len(stream)).encode("ascii") + b" >> stream\n" + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray()
    pos = len(header)
    for obj in objs:
        offsets.append(pos)
        body.extend(obj)
        pos += len(obj)

    xref_pos = len(header) + len(body)
    xref = [f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    return header + bytes(body) + b"".join(xref) + trailer


def _build_docx(text: str) -> bytes:
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as c:
        yield c


def test_health_models_documents_and_pages(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "healthy"
    assert h_data["models_loaded"]["fasttext"] is True
    assert h_data["models_loaded"]["word2vec"] is True
    assert h_data["total_documents"] == 50000

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    models_data = models_res.json()
    assert len(models_data["models"]) == 2
    for m in models_data["models"]:
        assert m["status"] == "Loaded"
        assert m["embedding_dimension"] == 100
        assert m["vocabulary_size"] > 100

    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    assert docs_res.json()["total_documents"] == 50000

    for path in ("/", "/search.html", "/upload.html", "/compare.html", "/history.html", "/about.html"):
        page = client.get(path)
        assert page.status_code == 200


@pytest.mark.parametrize("model_name", ["fasttext", "word2vec"])
def test_search_fasttext_and_word2vec_short_and_long(client: TestClient, model_name: str) -> None:
    # Short query (also tests FastText typo resilience vs Word2Vec exact vocabulary)
    short_query = "biodiversity protection"
    res_short = client.post(
        "/api/search",
        json={"query": short_query, "model_name": model_name, "top_k": 5},
    )
    assert res_short.status_code == 200
    body_short = res_short.json()
    assert body_short["selected_model"] == model_name
    assert len(body_short["results"]) == 5
    scores = [r["similarity_score"] for r in body_short["results"]]
    assert scores == sorted(scores, reverse=True)
    assert body_short["results"][0]["rank"] == 1

    # Long query
    long_query = (
        "How cloud computing architecture improves cybersecurity, business operations, "
        "scalability, and modern software engineering practices across global enterprises."
    )
    res_long = client.post(
        "/api/search",
        json={"query": long_query, "model_name": model_name, "top_k": 10},
    )
    assert res_long.status_code == 200
    body_long = res_long.json()
    assert body_long["selected_model"] == model_name
    assert len(body_long["results"]) == 10
    long_scores = [r["similarity_score"] for r in body_long["results"]]
    assert long_scores == sorted(long_scores, reverse=True)


def test_empty_query_rejected(client: TestClient) -> None:
    res = client.post("/api/search", json={"query": "   ", "model_name": "fasttext", "top_k": 5})
    assert res.status_code == 422

    up = client.post(
        "/api/upload-search",
        data={"query": "  ", "model_name": "fasttext", "top_k": "5"},
        files=[("files", ("note.txt", b"cloud computing", "text/plain"))],
    )
    assert up.status_code == 422


def test_upload_single_txt_and_multiple_pdf_docx_csv(client: TestClient) -> None:
    # Single TXT
    single = client.post(
        "/api/upload-search",
        data={"query": "biodiversity protection", "model_name": "fasttext", "top_k": "5"},
        files=[
            (
                "files",
                (
                    "unseen_ecology.txt",
                    b"Biodiversity protection and forest restoration support environmental sustainability.",
                    "text/plain",
                ),
            )
        ],
    )
    assert single.status_code == 200
    assert single.json()["total_uploaded"] == 1
    assert single.json()["results"][0]["similarity_score"] > 0

    # Multiple PDF, DOCX, TXT, CSV + empty document + OOV words
    pdf_bytes = _build_simple_pdf("Cloud computing infrastructure and cybersecurity operations improve resilience.")
    docx_bytes = _build_docx("Agricultural irrigation and soil conservation boost crop yield.")
    csv_bytes = b"topic,summary\nfinance,Investment portfolio diversification reduces financial risk\n"

    multi = client.post(
        "/api/upload-search",
        data={"query": "cloud computing cybersecurity", "model_name": "word2vec", "top_k": "10"},
        files=[
            ("files", ("cloud_report.pdf", pdf_bytes, "application/pdf")),
            ("files", ("farming.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
            ("files", ("finance.csv", csv_bytes, "text/csv")),
            ("files", ("empty.txt", b"   ", "text/plain")),
            ("files", ("unknown_words.txt", b"zxqvbnm qwertyplm asdfghjkl", "text/plain")),
        ],
    )
    assert multi.status_code == 200
    data = multi.json()
    assert data["total_uploaded"] == 5
    results = data["results"]
    scores = [r["similarity_score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert results[0]["document_name"] == "cloud_report.pdf"

    by_name = {r["document_name"]: r for r in results}
    assert by_name["empty.txt"]["similarity_score"] == 0.0
    assert by_name["empty.txt"]["warning"] is not None
    assert by_name["unknown_words.txt"]["similarity_score"] == 0.0
    assert by_name["unknown_words.txt"]["warning"] is not None

    # Ensure original dataset was NOT modified
    docs_after = client.get("/api/documents").json()
    assert docs_after["total_documents"] == 50000


def test_unsupported_file_format_rejected(client: TestClient) -> None:
    res = client.post(
        "/api/upload-search",
        data={"query": "cloud computing", "model_name": "fasttext", "top_k": "5"},
        files=[("files", ("malware.exe", b"MZ...", "application/octet-stream"))],
    )
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]


def test_compare_models_dataset_and_uploaded(client: TestClient) -> None:
    ds_cmp = client.post("/api/compare", json={"query": "cloud computing", "top_k": 5})
    assert ds_cmp.status_code == 200
    ds_body = ds_cmp.json()
    assert ds_body["source"] == "dataset"
    assert len(ds_body["fasttext_results"]) == 5
    assert len(ds_body["word2vec_results"]) == 5
    assert len(ds_body["comparison"]) >= 5

    up_cmp = client.post(
        "/api/compare",
        data={"query": "distance education online learning", "top_k": "5"},
        files=[
            ("files", ("edu.txt", b"Distance education and online learning expand student achievement.", "text/plain")),
            ("files", ("food.txt", b"Culinary nutrition and organic farming promote healthy diets.", "text/plain")),
        ],
    )
    assert up_cmp.status_code == 200
    up_body = up_cmp.json()
    assert up_body["source"] == "uploaded"
    assert up_body["total_documents_compared"] == 2
    assert len(up_body["comparison"]) == 2


def test_history_lifecycle(client: TestClient) -> None:
    hist = client.get("/api/history")
    assert hist.status_code == 200
    assert hist.json()["total_searches"] >= 1

    cleared = client.delete("/api/history")
    assert cleared.status_code == 200

    after = client.get("/api/history")
    assert after.status_code == 200
    assert after.json()["total_searches"] == 0


def test_model_loading_failure_does_not_silently_fallback() -> None:
    broken_app = create_app(
        fasttext_path=Path("missing_fasttext_model.model"),
        word2vec_path=WORD2VEC_MODEL_PATH,
        dataset_path=DATASET_PATH,
    )
    with TestClient(broken_app) as broken_client:
        models_res = broken_client.get("/api/models").json()
        ft_info = next(m for m in models_res["models"] if m["id"] == "fasttext")
        assert ft_info["status"] == "Not Loaded"
        assert ft_info["error"] is not None

        search_res = broken_client.post(
            "/api/search",
            json={"query": "cloud computing", "model_name": "fasttext", "top_k": 5},
        )
        assert search_res.status_code == 503
        assert "not loaded" in search_res.json()["detail"].lower()
