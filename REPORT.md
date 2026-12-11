# Project Report: Semantic Similarity Search System

## 1. Executive Summary

This report documents the analysis, remediation, system design, implementation, and validation of the **Semantic Similarity Search System** web application. Built on **FastAPI** and a responsive **HTML5/CSS3/JavaScript** dashboard, the application retrieves semantically similar documents from a **50,000-document multi-domain corpus** and supports dynamic, in-memory similarity analysis for newly uploaded unseen files (`TXT`, `PDF`, `DOCX`, and `CSV`) using **FastText** and **Word2Vec** embeddings with **Cosine Similarity**.

---

## 2. Artifact & Notebook Audit Findings

Inspection of [`Semantic_Similarity_Search_System.ipynb`](Semantic_Similarity_Search_System.ipynb), [`semantic_similarity_dataset_50000.csv`](semantic_similarity_dataset_50000.csv), and the saved model/embedding artifacts revealed the following key facts:

1. **Dataset Structure**:
   - `semantic_similarity_dataset_50000.csv` contains **50,000 rows × 5 columns**: `document_id`, `catagory`, `titile`, `content`, and `keyword` across 16 balanced categories (3,125 documents per category).
   - Searchable text combines `titile + ' ' + content + ' ' + keyword` (`combine_document_fields`).

2. **FastText Model & Split Alignment**:
   - `fasttext_model.model` (plus `fasttext_model.model.wv.vectors_ngrams.npy`) is a 100-dimensional Skip-gram FastText model (`window=5`, `min_count=2`, `min_n=3`, `max_n=6`, `epochs=20`) with a **vocabulary of 844 words** trained on 40,000 documents (`train_test_split(..., test_size=0.20, random_state=42)`).
   - FastText tokenization uses `str(text).lower().split()` on `combined_text`.
   - `train_embeddings.npy` `(40000, 100)` and `test_embeddings.npy` `(10000, 100)` matched the deterministic `random_state=42` split (`0.00000000` max vector difference verified against `fasttext_test_data.pkl` and live model inference).
   - At startup, the backend aligns `train_embeddings.npy` and `test_embeddings.npy` in memory back to the 50,000-row CSV order without altering the original `.npy` files.

3. **Word2Vec Issue Identified & Remediated**:
   - In the original Colab notebook (Cells 20–26), `data['processed_text'].tolist()`—a list of space-joined strings rather than lists of word tokens—was passed to `Word2Vec.build_vocab()` and `Word2Vec.train()`. As a result, Gensim trained on individual characters (`vocabulary_size = 27`: space and `'a'`–`'z'`), and `document_embeddings.npy` averaged character vectors.
   - With user approval, the original character-level files were preserved in `backups/original_char_word2vec/` and `semantic_word2vec.model` was retrained on properly tokenized, lemmatized words (`[preprocess_text(t).split() for t in combined_text]`) using the exact notebook hyperparameters (`vector_size=100, window=5, min_count=2, sg=1, negative=5, epochs=20, seed=42`).
   - Resulting model: **458 lemmatized vocabulary words**, **100 dimensions**, and regenerated `document_embeddings.npy` with shape `(50000, 100)` (`float32`, **0 zero-norm rows**).

---

## 3. System Architecture & Implemented Modules

### Backend (`backend/`)
- **Startup Lifespan (`backend/main.py`)**: Loads NLTK resources, both Gensim models (`ModelRegistry`), the 50,000-document CSV, and aligned embedding matrices once at startup.
- **Preprocessing (`backend/services/preprocessing.py`)**: Implements the exact 12-step NLTK pipeline (`preprocess_text`) for Word2Vec and `str.lower().split()` (`tokenize_for_fasttext`) for FastText.
- **Embedding & Similarity (`backend/services/embedding_service.py`, `similarity_service.py`)**: Mean-pools word vectors, detects out-of-vocabulary (OOV) tokens and zero-norm vectors, computes cosine similarity via scikit-learn/NumPy without division-by-zero errors, and ranks results strictly in descending order.
- **Unseen File Extraction (`backend/utils/file_extractor.py`)**: Extracts text in memory from `.txt`, `.pdf` (`pypdf`), `.docx` (`python-docx`), and `.csv` (`pandas`), enforcing format and 10 MB per-file size limits.
- **Explicit Error Handling**: If either model fails to load, `ModelRegistry` marks it `Not Loaded` with the exact error and returns HTTP `503` on search rather than silently falling back to the other model.

### Frontend (`frontend/`)
- **Dashboard (`index.html`)**: Corpus stats, live health indicator, session search counter, model cards with dimension/vocab/status, and persistent model selector.
- **Semantic Search (`search.html`)**: Plain-English search across 50,000 documents, Top-K selector (`5`, `10`, `20`, `50`), similarity progress bars, full-text modal, clipboard copy, and CSV export.
- **Test Your Documents (`upload.html`)**: Drag-and-drop multi-file uploader for unseen documents, dynamic ranking cards, OOV/empty-doc warnings, and CSV export.
- **Compare Models (`compare.html`)**: Side-by-side FastText vs. Word2Vec comparison on either the 50,000-document dataset or newly uploaded files, with an HTML5 Canvas grouped bar chart and rank winner indicators.
- **Search History (`history.html`)**: Session log with one-click Repeat Search and Clear History actions.
- **About Project (`about.html`)**: Architecture, preprocessing summary, and API endpoint reference.

---

## 4. Model Comparison Observations (Live FastAPI Server)

Running live queries against `uvicorn backend.main:app` produced the following cosine similarity rankings:

| Query | Model | Rank 1 Document | Score | Rank 2 Document | Score | Notes |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| `"biodiversity protection"` | **FastText** | `DOC42167` (*How biodiversity protection Supports local habitats*) | `0.662025` | `DOC21159` (*Recent Developments in biodiversity protection*) | `0.659755` | Relevant environmental documents ranked at top |
| `"biodiversity protection"` | **Word2Vec** | `DOC42503` (*Practical Approaches to biodiversity protection*) | `0.807554` | `DOC29927` (*The Role of biodiversity protection in sustainable development*) | `0.782901` | Relevant environmental documents ranked at top |
| `"bio divesity"` (typo) | **FastText** | `DOC23079` (*Improving environmental impact Through biodiversity protection*) | `0.656811` | `DOC49959` (*How biodiversity protection Supports environmental impact*) | `0.644008` | Matches notebook Cell 45/46 (`DOC23079`, `0.6568`) via subword n-grams |
| `"bio divesity"` (typo) | **Word2Vec** | `DOC00001` | `0.000000` | `DOC00002` | `0.000000` | Emits OOV warning (`bio`, `divesity`) safely without crashing |
| `"cloud computing cybersecurity"` | **FastText** | `DOC05441` (*Improving software systems Through cloud computing*) | `0.708366` | `DOC45009` (*The Role of cloud computing in software systems*) | `0.697668` | Technology/cloud docs ranked highest |
| `"cloud computing cybersecurity"` | **Word2Vec** | `DOC42193` (*Challenges and Opportunities in cloud computing*) | `0.823838` | `DOC29873` (*A Guide to cloud computing*) | `0.815151` | Technology/cloud docs ranked highest |

**Key Takeaway**: FastText excels on misspellings and unseen morphological variants due to character n-gram subword embeddings (`min_n=3, max_n=6`), whereas word-level Word2Vec produces focused semantic neighborhoods for in-vocabulary lemmatized terms while surfacing explicit OOV warnings when unknown tokens appear.

---

## 5. Validation & Test Results

Executed `.\.venv\Scripts\python.exe -m pytest -v` on [`tests/test_app.py`](tests/test_app.py): **9/9 tests passed** in `28.86s`.

| Test Case | Coverage | Result |
| :--- | :--- | :---: |
| `test_health_models_documents_and_pages` | `/api/health`, `/api/models`, `/api/documents`, and all 6 HTML pages | PASSED |
| `test_search_fasttext_and_word2vec_short_and_long[fasttext]` | Short & long query search, descending score order, Rank 1 highest | PASSED |
| `test_search_fasttext_and_word2vec_short_and_long[word2vec]` | Short & long query search, descending score order, Rank 1 highest | PASSED |
| `test_empty_query_rejected` | Empty/whitespace queries rejected with HTTP `422` on search & upload | PASSED |
| `test_upload_single_txt_and_multiple_pdf_docx_csv` | Single TXT, multi-file PDF/DOCX/CSV, empty doc, OOV doc, dataset unchanged (50,000) | PASSED |
| `test_unsupported_file_format_rejected` | Unsupported `.exe` upload rejected with HTTP `400` | PASSED |
| `test_compare_models_dataset_and_uploaded` | `/api/compare` on both 50,000-doc corpus and uploaded files | PASSED |
| `test_history_lifecycle` | `GET /api/history` and `DELETE /api/history` | PASSED |
| `test_model_loading_failure_does_not_silently_fallback` | Missing model file reports `Not Loaded` and HTTP `503` without fallback | PASSED |
