# Semantic Similarity Search System

A full-stack AI-powered **Semantic Similarity Search System** built with **Python FastAPI**, **HTML5/CSS3/JavaScript**, **Gensim (FastText & Word2Vec)**, **NumPy**, **Pandas**, and **scikit-learn**. It supports plain-English semantic retrieval over **50,000 indexed documents** as well as dynamic, in-memory similarity testing on **newly uploaded unseen documents** (`TXT`, `PDF`, `DOCX`, and `CSV`), plus side-by-side **FastText vs. Word2Vec** comparison.

---

## 1. Project Overview

- **Existing Corpus Search**: Searches 50,000 multi-domain documents across 16 categories using cosine similarity on 100-dimensional pooled document vectors.
- **Unseen Document Testing ("Test Your Own Documents")**: Extracts text from uploaded `.txt`, `.pdf`, `.docx`, and `.csv` files in memory, applies the exact model-specific preprocessing pipeline, generates embeddings dynamically, and ranks documents without modifying the training dataset.
- **Model Selection**: Switch cleanly between **FastText** and **Word2Vec** without mixing embedding spaces. Failed model loads surface explicit errors instead of silent fallback.
- **Model Comparison**: Evaluates the same query across FastText and Word2Vec side by side on either the 50,000-document dataset or newly uploaded files, with a bar chart and rank comparison table.
- **Session Search History**: Tracks queries, selected models, timestamps, and result counts for the active session, with one-click repeat and clear actions.

---

## 2. Project Architecture

```text
e:\Semantic Similarity Search System\
├── backend/
│   ├── main.py                      # FastAPI entry point, lifespan startup, static serving
│   ├── config.py                    # Paths, upload limits, allowed extensions, model IDs
│   ├── api/
│   │   ├── models.py                # GET /api/health, /api/models, /api/documents
│   │   ├── search.py                # POST /api/search
│   │   ├── upload.py                # POST /api/upload-search
│   │   ├── comparison.py            # POST /api/compare
│   │   └── history.py               # GET & DELETE /api/history
│   ├── services/
│   │   ├── model_loader.py          # ModelRegistry, load_fasttext_model(), load_word2vec_model()
│   │   ├── preprocessing.py         # Exact 12-step NLTK pipeline + FastText tokenization
│   │   ├── embedding_service.py     # Pooled vector generation + OOV/zero-vector handling
│   │   ├── similarity_service.py    # Cosine similarity & descending ranking
│   │   └── document_service.py      # Dataset loading, FastText 50k alignment, session history
│   ├── schemas/
│   │   └── request_response.py      # Pydantic request/response schemas
│   └── utils/
│       └── file_extractor.py        # TXT, PDF, DOCX, CSV text extraction
├── frontend/
│   ├── index.html                   # Dashboard & Model Selection
│   ├── search.html                  # Semantic Search page
│   ├── upload.html                  # Test Your Own Documents page
│   ├── compare.html                 # Compare Models page
│   ├── history.html                 # Search History page
│   ├── about.html                   # About Project & API overview
│   ├── css/style.css                # Modern SaaS responsive styling
│   └── js/app.js                    # Fetch helpers, model state, CSV export, modals
├── tests/
│   └── test_app.py                  # Automated pytest validation suite
├── backups/original_char_word2vec/  # Backup of original character-level Word2Vec artifacts
├── semantic_similarity_dataset_50000.csv
├── fasttext_model.model
├── fasttext_model.model.wv.vectors_ngrams.npy
├── train_embeddings.npy
├── test_embeddings.npy
├── fasttext_test_data.pkl
├── semantic_word2vec.model
├── document_embeddings.npy
├── Semantic_Similarity_Search_System.ipynb
├── requirements.txt
├── README.md
└── REPORT.md
```

---

## 3. Existing Model & Dataset Information

### Dataset
- File: `semantic_similarity_dataset_50000.csv` (50,000 rows × 5 columns: `document_id`, `catagory`, `titile`, `content`, `keyword`).
- Searchable document text combines `titile + ' ' + content + ' ' + keyword`.

### Trained Models
| Model | File(s) | Dimension | Vocabulary Size | Preprocessing / Tokenization | Precomputed Embeddings |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **FastText** (Skip-gram, `min_n=3`, `max_n=6`, `epochs=20`) | `fasttext_model.model` + `fasttext_model.model.wv.vectors_ngrams.npy` | `100` | `844` words (+ subword n-grams) | `str(text).lower().split()` on combined fields | `train_embeddings.npy` `(40000, 100)` + `test_embeddings.npy` `(10000, 100)` aligned via `train_test_split(..., test_size=0.20, random_state=42)` |
| **Word2Vec** (Skip-gram, `window=5`, `min_count=2`, `epochs=20`) | `semantic_word2vec.model` | `100` | `458` lemmatized words | 12-step NLTK pipeline (lowercase, HTML/URL/email/number/punctuation removal, `word_tokenize`, stopword removal, length > 1, `WordNetLemmatizer`) | `document_embeddings.npy` `(50000, 100)` |

> Note: The original `semantic_word2vec.model` in the notebook had accidentally been trained on strings instead of token lists (yielding a 27-character vocabulary). It was backed up under `backups/original_char_word2vec/` and retrained on properly tokenized words using the exact notebook hyperparameters and preprocessing pipeline.

---

## 4. Required Dependencies

Listed in `requirements.txt`:
- `fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`
- `gensim`, `numpy`, `pandas`, `scikit-learn`, `nltk`
- `pypdf`, `python-docx`
- `pytest`, `httpx`

---

## 5. Installation & Running (Windows PowerShell)

1. Open PowerShell in `e:\Semantic Similarity Search System`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Start the FastAPI backend (which also serves the frontend):

```powershell
uvicorn backend.main:app --reload
```

3. Open the application in your browser:
- **Frontend Web App**: `http://127.0.0.1:8000`
- **Interactive Swagger API Docs**: `http://127.0.0.1:8000/docs`
- **ReDoc API Reference**: `http://127.0.0.1:8000/redoc`

---

## 6. API Endpoint Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns server health, model load booleans, document count, and session search count. |
| `GET` | `/api/models` | Lists FastText and Word2Vec metadata (dimension, vocabulary size, `Loaded` / `Not Loaded` status, errors). |
| `GET` | `/api/documents` | Returns total document count (`50000`), category counts, columns, and sample records. |
| `POST` | `/api/search` | JSON body `{ "query": "...", "model_name": "fasttext" \| "word2vec", "top_k": 10 }`. Returns cosine-ranked documents. |
| `POST` | `/api/upload-search` | Multipart form (`query`, `model_name`, `top_k`, `files[]`). Extracts text from `.txt`/`.pdf`/`.docx`/`.csv`, embeds dynamically, and returns ranked results. |
| `POST` | `/api/compare` | Accepts JSON (`query`, `top_k`) for dataset comparison or `multipart/form-data` (`query`, `top_k`, `files[]`) for unseen documents. Returns side-by-side FastText and Word2Vec ranks and scores. |
| `GET` | `/api/history` | Returns session search history entries. |
| `DELETE` | `/api/history` | Clears session search history. |

---

## 7. How to Test with New Unseen Documents

1. Navigate to **Test Your Documents** (`http://127.0.0.1:8000/upload.html`).
2. Drag and drop or browse one or multiple `.txt`, `.pdf`, `.docx`, or `.csv` files (up to 10 MB per file, max 25 files).
3. Enter a plain-English query, select **FastText** or **Word2Vec**, choose Top-K, and click **Analyze Documents**.
4. Inspect ranked cards, OOV/empty-document warnings, full extracted text modal, and export results as CSV.

---

## 8. Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
