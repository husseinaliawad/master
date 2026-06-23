from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_XLSX = PROJECT_ROOT / "linkedin_job_posts_insights.xlsx"
DATA_DIR = PROJECT_ROOT / "data"
DATA_XLSX = DATA_DIR / "jobs.xlsx"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Cleaned data
CLEANED_PATH = ARTIFACTS_DIR / "jobs_cleaned.parquet"
CLEANED_PKL_PATH = ARTIFACTS_DIR / "jobs_cleaned.pkl"

# Lexical artifacts
TFIDF_PATH = ARTIFACTS_DIR / "tfidf.joblib"
X_TFIDF_PATH = ARTIFACTS_DIR / "X_tfidf.npz"

# Semantic artifacts (SBERT embeddings)
X_SEM_PATH = ARTIFACTS_DIR / "X_sem.npz"
SBERT_MODEL_NAME_PATH = ARTIFACTS_DIR / "sbert_model_name.txt"
CROSS_ENCODER_MODEL_NAME_PATH = ARTIFACTS_DIR / "cross_encoder_model_name.txt"

RANDOM_STATE = 42


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
