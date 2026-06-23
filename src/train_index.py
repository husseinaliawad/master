import os

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    CLEANED_PATH,
    CLEANED_PKL_PATH,
    SBERT_MODEL_NAME_PATH,
    TFIDF_PATH,
    X_SEM_PATH,
    X_TFIDF_PATH,
    ensure_dirs,
)


def _load_parquet_compat(parquet_path, pickle_path):
    try:
        if parquet_path.exists():
            return pd.read_parquet(parquet_path)
        return pd.read_pickle(pickle_path)
    except Exception:
        return pd.read_pickle(pickle_path)


def _sanitize_ssl_env() -> None:
    cert_file = os.environ.get("SSL_CERT_FILE")
    if cert_file and not os.path.exists(cert_file):
        os.environ.pop("SSL_CERT_FILE", None)

    cert_dir = os.environ.get("SSL_CERT_DIR")
    if cert_dir and not os.path.exists(cert_dir):
        os.environ.pop("SSL_CERT_DIR", None)


def main() -> None:
    ensure_dirs()

    if not CLEANED_PATH.exists() and not CLEANED_PKL_PATH.exists():
        raise FileNotFoundError("Cleaned data not found. Run: python -m src.prepare_data")

    df = _load_parquet_compat(CLEANED_PATH, CLEANED_PKL_PATH)
    if "doc" not in df.columns:
        raise ValueError("Missing 'doc' column in cleaned data.")

    docs = df["doc"].fillna("").astype(str).tolist()

    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        max_df=0.9,
        max_features=60000,
    )
    X_tfidf = tfidf.fit_transform(docs)

    sbert_name = "sentence-transformers/all-MiniLM-L6-v2"
    _sanitize_ssl_env()
    model = SentenceTransformer(sbert_name)

    X_sem = model.encode(
        docs,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    joblib.dump(tfidf, TFIDF_PATH)
    sparse.save_npz(X_TFIDF_PATH, X_tfidf)
    np.savez_compressed(X_SEM_PATH, X=X_sem)

    SBERT_MODEL_NAME_PATH.write_text(sbert_name, encoding="utf-8")

    print("Train index complete (TF-IDF + SBERT)")
    print(f"TF-IDF saved: {TFIDF_PATH}")
    print(f"X_tfidf:      {X_TFIDF_PATH}")
    print(f"X_sem (SBERT): {X_SEM_PATH}")
    print(f"SBERT model:  {sbert_name}")


if __name__ == "__main__":
    main()
