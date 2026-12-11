"""Application configuration and artifact path definitions."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Existing dataset & model artifact paths at workspace root (preserved in place)
DATASET_PATH = BASE_DIR / "semantic_similarity_dataset_50000.csv"
FASTTEXT_MODEL_PATH = BASE_DIR / "fasttext_model.model"
WORD2VEC_MODEL_PATH = BASE_DIR / "semantic_word2vec.model"

# Saved embedding matrices
WORD2VEC_EMBEDDINGS_PATH = BASE_DIR / "document_embeddings.npy"
FASTTEXT_TRAIN_EMBEDDINGS_PATH = BASE_DIR / "train_embeddings.npy"
FASTTEXT_TEST_EMBEDDINGS_PATH = BASE_DIR / "test_embeddings.npy"
FASTTEXT_TEST_DATA_PATH = BASE_DIR / "fasttext_test_data.pkl"

# Backup directory for original character-level Word2Vec artifacts
BACKUP_DIR = BASE_DIR / "backups" / "original_char_word2vec"

# Frontend directory
FRONTEND_DIR = BASE_DIR / "frontend"

# Upload & validation limits
ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx", ".csv"}
MAX_UPLOAD_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB per file
MAX_UPLOAD_FILES = 25
ALLOWED_TOP_K = {5, 10, 20, 50}
DEFAULT_TOP_K = 10
RANDOM_STATE = 42
TEST_SPLIT_SIZE = 0.20

# Model identifiers
MODEL_FASTTEXT = "fasttext"
MODEL_WORD2VEC = "word2vec"
SUPPORTED_MODELS = {MODEL_FASTTEXT, MODEL_WORD2VEC}
