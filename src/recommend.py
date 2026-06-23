import os
import re
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.neighbors import NearestNeighbors

from src.config import (
    CLEANED_PATH,
    CLEANED_PKL_PATH,
    CROSS_ENCODER_MODEL_NAME_PATH,
    SBERT_MODEL_NAME_PATH,
    TFIDF_PATH,
    X_SEM_PATH,
    X_TFIDF_PATH,
)

DEFAULT_CANDIDATES = 250
SEMANTIC_WEIGHT = 0.4
LEXICAL_WEIGHT = 0.6

# Cross-encoder rerank controls
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_TOP_N = 100
RERANK_ALPHA = 0.7
BONUS_HIGH = 0.1
BONUS_TITLE = 0.3

EMPLOYMENT_MAP = {
    "full-time": ["full time", "full-time", "fulltime"],
    "part-time": ["part time", "part-time", "parttime"],
    "contract": ["contract", "contractor"],
    "internship": ["intern", "internship"],
}

SENIORITY_MAP = {
    "senior": ["senior", "principal", "staff", "lead"],
    "junior": ["junior", "jr", "entry", "graduate"],
    "mid": ["mid", "mid level", "mid-level", "mid senior", "mid-senior"],
}

LOCATION_HINTS = [
    "united states",
    "usa",
    "united kingdom",
    "uk",
    "london",
    "new york",
    "nyc",
    "san francisco",
    "bay area",
    "boston",
    "toronto",
    "canada",
    "germany",
    "berlin",
    "paris",
    "france",
    "dubai",
    "uae",
    "riyadh",
    "saudi",
    "india",
    "bangalore",
    "bengaluru",
    "singapore",
    "australia",
    "sydney",
]

WORK_MODE_MAP = {
    "remote": ["remote"],
    "hybrid": ["hybrid"],
    "onsite": ["onsite", "on site", "on-site"],
}

WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    return WHITESPACE_RE.sub(" ", text)


def _has_phrase(text: str, phrase: str) -> bool:
    pattern = r"\b" + re.escape(phrase).replace("\\ ", "\\s+") + r"\b"
    return re.search(pattern, text) is not None


def _minmax(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    min_v = float(scores.min())
    max_v = float(scores.max())
    if max_v - min_v < 1e-12:
        return np.zeros_like(scores)
    return (scores - min_v) / (max_v - min_v)


def _tokenize(text: str) -> List[str]:
    tokens = re.split(r"[^a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 2]


def _load_parquet_compat(parquet_path, pickle_path):
    try:
        if parquet_path.exists():
            return pd.read_parquet(parquet_path)
        return pd.read_pickle(pickle_path)
    except Exception:
        return pd.read_pickle(pickle_path)


def _series_equals(series: pd.Series, value: str) -> np.ndarray:
    if not value:
        return np.zeros(len(series), dtype=bool)
    return series.fillna("").eq(value).to_numpy()


def _sanitize_ssl_env() -> None:
    # Broken SSL_CERT_FILE / SSL_CERT_DIR causes HF/httpx startup failures.
    cert_file = os.environ.get("SSL_CERT_FILE")
    if cert_file and not os.path.exists(cert_file):
        os.environ.pop("SSL_CERT_FILE", None)

    cert_dir = os.environ.get("SSL_CERT_DIR")
    if cert_dir and not os.path.exists(cert_dir):
        os.environ.pop("SSL_CERT_DIR", None)


class HybridRecommender:
    def __init__(self) -> None:
        if not CLEANED_PATH.exists() and not CLEANED_PKL_PATH.exists():
            raise FileNotFoundError("Cleaned data not found. Run python -m src.prepare_data")
        if not TFIDF_PATH.exists() or not X_TFIDF_PATH.exists():
            raise FileNotFoundError("TF-IDF artifacts not found. Run python -m src.train_index")
        if not X_SEM_PATH.exists() or not SBERT_MODEL_NAME_PATH.exists():
            raise FileNotFoundError("SBERT artifacts not found. Run python -m src.train_index")

        self.df = _load_parquet_compat(CLEANED_PATH, CLEANED_PKL_PATH)
        self.tfidf = joblib.load(TFIDF_PATH)
        self.X_tfidf = sparse.load_npz(X_TFIDF_PATH)

        with np.load(X_SEM_PATH) as data:
            self.X_sem = data["X"]

        sbert_name = SBERT_MODEL_NAME_PATH.read_text(encoding="utf-8").strip()
        _sanitize_ssl_env()
        self.sbert = SentenceTransformer(sbert_name)

        try:
            if CROSS_ENCODER_MODEL_NAME_PATH.exists():
                self.cross_encoder_name = CROSS_ENCODER_MODEL_NAME_PATH.read_text(
                    encoding="utf-8"
                ).strip()
            else:
                CROSS_ENCODER_MODEL_NAME_PATH.write_text(CROSS_ENCODER_NAME, encoding="utf-8")
                self.cross_encoder_name = CROSS_ENCODER_NAME
        except Exception:
            self.cross_encoder_name = CROSS_ENCODER_NAME

        self.cross_encoder: Optional[CrossEncoder] = None
        self.cross_encoder_failed = False

        self.nn = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nn.fit(self.X_sem)

    def _get_cross_encoder(self) -> Optional[CrossEncoder]:
        if self.cross_encoder_failed:
            return None
        if self.cross_encoder is not None:
            return self.cross_encoder
        try:
            _sanitize_ssl_env()
            self.cross_encoder = CrossEncoder(self.cross_encoder_name, device="cpu")
            return self.cross_encoder
        except Exception:
            self.cross_encoder_failed = True
            self.cross_encoder = None
            return None

    def _extract_filters(self, query: str) -> Dict[str, List[str]]:
        filters: Dict[str, List[str]] = {
            "employment": [],
            "seniority": [],
            "locations": [],
            "work_modes": [],
        }

        for key, variants in EMPLOYMENT_MAP.items():
            if any(v in query for v in variants):
                filters["employment"].append(key)

        for key, variants in SENIORITY_MAP.items():
            if any(v in query for v in variants):
                filters["seniority"].append(key)

        for loc in LOCATION_HINTS:
            if _has_phrase(query, loc):
                filters["locations"].append(loc)

        for key, variants in WORK_MODE_MAP.items():
            if any(v in query for v in variants):
                filters["work_modes"].append(key)

        return filters

    def _build_filter_mask(self, df: pd.DataFrame, query: str) -> Tuple[pd.Series, List[str]]:
        mask = pd.Series(True, index=df.index)
        applied: List[str] = []
        filters = self._extract_filters(query)

        if filters["employment"]:
            emp_mask = pd.Series(False, index=df.index)
            for key in filters["employment"]:
                if key == "full-time":
                    emp_mask |= df["employment_lc"].str.contains("full", na=False)
                elif key == "part-time":
                    emp_mask |= df["employment_lc"].str.contains("part", na=False)
                elif key == "contract":
                    emp_mask |= df["employment_lc"].str.contains("contract", na=False)
                elif key == "internship":
                    emp_mask |= df["employment_lc"].str.contains("intern", na=False)
            mask &= emp_mask
            applied.append(f"employment={','.join(filters['employment'])}")

        if filters["seniority"]:
            sen_mask = pd.Series(False, index=df.index)
            for key in filters["seniority"]:
                if key == "senior":
                    sen_mask |= df["seniority_lc"].str.contains(
                        "senior|principal|staff|lead", regex=True, na=False
                    )
                elif key == "junior":
                    sen_mask |= df["seniority_lc"].str.contains(
                        "junior|jr|entry|graduate", regex=True, na=False
                    )
                elif key == "mid":
                    sen_mask |= df["seniority_lc"].str.contains("mid", regex=True, na=False)
            mask &= sen_mask
            applied.append(f"seniority={','.join(filters['seniority'])}")

        if filters["locations"]:
            loc_mask = pd.Series(False, index=df.index)
            for loc in filters["locations"]:
                loc_mask |= df["location_lc"].str.contains(loc, na=False)
            mask &= loc_mask
            applied.append(f"location={','.join(filters['locations'])}")

        if filters["work_modes"]:
            wm_mask = pd.Series(False, index=df.index)
            text = (
                df["job_title_lc"].fillna("")
                + " "
                + df["location_lc"].fillna("")
                + " "
                + df["employment_lc"].fillna("")
            )
            if "remote" in filters["work_modes"]:
                wm_mask |= text.str.contains("remote", na=False)
            if "hybrid" in filters["work_modes"]:
                wm_mask |= text.str.contains("hybrid", na=False)
            if "onsite" in filters["work_modes"]:
                wm_mask |= text.str.contains(r"on[-\s]?site|onsite", regex=True, na=False)
            mask &= wm_mask
            applied.append(f"work_mode={','.join(filters['work_modes'])}")

        return mask, applied

    def _filter_candidate_indices(self, query: str, cand_idx: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        if cand_idx.size == 0:
            return cand_idx, []
        cand_df = self.df.iloc[cand_idx]
        mask, applied = self._build_filter_mask(cand_df, query)
        if not applied:
            return cand_idx, []
        if mask.any():
            return cand_idx[mask.to_numpy()], applied
        return np.array([], dtype=int), applied

    def _semantic_candidates(self, q_sem: np.ndarray, n_neighbors: int) -> np.ndarray:
        total_rows = self.df.shape[0]
        if total_rows == 0:
            return np.array([], dtype=int)
        n_neighbors = min(max(1, int(n_neighbors)), total_rows)
        idx = self.nn.kneighbors(q_sem, n_neighbors=n_neighbors, return_distance=False)
        return idx[0].astype(int)

    def _build_relevance_masks(
        self,
        cand_df: pd.DataFrame,
        seed_row: Optional[pd.Series],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if seed_row is None or cand_df.empty:
            n = len(cand_df)
            return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)

        seed_job_function = str(seed_row.get("job_function_lc", "")).strip()
        seed_industry = str(seed_row.get("industry_lc", "")).strip()
        seed_seniority = str(seed_row.get("seniority_lc", "")).strip()
        seed_employment = str(seed_row.get("employment_lc", "")).strip()
        seed_title = str(seed_row.get("job_title_lc", "")).strip()

        same_job_function = _series_equals(cand_df["job_function_lc"], seed_job_function)
        same_industry = _series_equals(cand_df["industry_lc"], seed_industry)
        same_seniority = _series_equals(cand_df["seniority_lc"], seed_seniority)
        same_employment = _series_equals(cand_df["employment_lc"], seed_employment)
        same_title = _series_equals(cand_df["job_title_lc"], seed_title)

        high_rel = same_job_function | same_industry
        mid_rel = (~high_rel) & (same_seniority | same_employment)
        return high_rel, mid_rel, same_title

    def _prioritize_candidates(
        self,
        cand_idx: np.ndarray,
        seed_row: Optional[pd.Series],
        candidate_k: int,
    ) -> np.ndarray:
        if cand_idx.size == 0:
            return cand_idx
        if seed_row is None:
            return cand_idx[:candidate_k]

        cand_df = self.df.iloc[cand_idx]
        high_rel, mid_rel, _ = self._build_relevance_masks(cand_df, seed_row)
        low_rel = ~(high_rel | mid_rel)

        # Precision boost: prefer candidates likely to be relevance grade >= 2.
        prioritized = np.concatenate(
            [cand_idx[high_rel], cand_idx[mid_rel], cand_idx[low_rel]]
        )
        return prioritized[:candidate_k]

    def _exclude_by_orig_row_id(self, cand_idx: np.ndarray, orig_row_id: Optional[int]) -> np.ndarray:
        if cand_idx.size == 0 or orig_row_id is None:
            return cand_idx
        cand_orig = self.df.iloc[cand_idx]["orig_row_id"].astype(int).to_numpy()
        return cand_idx[cand_orig != int(orig_row_id)]

    def _explain_overlap(self, query: str, doc: str) -> str:
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return ""
        counts: Dict[str, int] = {}
        for token in _tokenize(doc):
            if token in q_tokens:
                counts[token] = counts.get(token, 0) + 1
        if not counts:
            return ""
        ordered = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        return ", ".join([t for t, _ in ordered[:12]])

    def _apply_diversity(self, df: pd.DataFrame, k: int, max_per_company: int) -> pd.DataFrame:
        if df.empty:
            return df
        if max_per_company <= 0:
            return df.head(k)

        rows = []
        seen = set()
        company_counts: Dict[str, int] = {}

        for _, row in df.iterrows():
            key = (row["job_title_lc"], row["company_lc"], row["location_lc"])
            if key in seen:
                continue
            company = row["company_name"]
            if company_counts.get(company, 0) >= max_per_company:
                continue
            seen.add(key)
            company_counts[company] = company_counts.get(company, 0) + 1
            rows.append(row)
            if len(rows) >= k:
                break

        return pd.DataFrame(rows)

    def recommend(
        self,
        query: str,
        k: int = 10,
        max_per_company: int = 2,
        use_filters: bool = True,
        semantic_candidates: int = DEFAULT_CANDIDATES,
        use_rerank: bool = False,
        seed_row: Optional[pd.Series] = None,
        exclude_orig_row_id: Optional[int] = None,
        alpha: float = RERANK_ALPHA,
        bonus_high: float = BONUS_HIGH,
        bonus_title: float = BONUS_TITLE,
        rerank_top_n: int = RERANK_TOP_N,
    ) -> pd.DataFrame:
        query_norm = _normalize_text(query)
        if self.df.empty:
            return pd.DataFrame()

        q_tfidf = self.tfidf.transform([query_norm])
        q_sem = self.sbert.encode([query_norm], normalize_embeddings=True)

        total_rows = len(self.df)
        candidate_k = min(max(1, int(semantic_candidates)), total_rows)

        extra = 1 if exclude_orig_row_id is not None and candidate_k < total_rows else 0
        cand_idx = self._semantic_candidates(q_sem, candidate_k + extra)

        if exclude_orig_row_id is None and seed_row is not None:
            try:
                exclude_orig_row_id = int(seed_row.get("orig_row_id"))
            except Exception:
                exclude_orig_row_id = None

        cand_idx = self._exclude_by_orig_row_id(cand_idx, exclude_orig_row_id)
        cand_idx = self._prioritize_candidates(cand_idx, seed_row, candidate_k)

        if cand_idx.size == 0:
            return pd.DataFrame()

        applied: List[str] = []
        if use_filters:
            filtered_idx, applied = self._filter_candidate_indices(query_norm, cand_idx)
            if filtered_idx.size == 0 and applied:
                if "fallback_unfiltered" not in applied:
                    applied = applied + ["fallback_unfiltered"]
            else:
                cand_idx = filtered_idx

        if cand_idx.size == 0:
            return pd.DataFrame()

        lexical = (self.X_tfidf[cand_idx] @ q_tfidf.T).toarray().ravel()
        semantic_scores = (self.X_sem[cand_idx] @ q_sem.T).ravel()

        lex_norm = _minmax(lexical)
        sem_norm = _minmax(semantic_scores)
        hybrid_scores = SEMANTIC_WEIGHT * sem_norm + LEXICAL_WEIGHT * lex_norm

        cand = self.df.iloc[cand_idx].copy()
        cand["hybrid_score"] = hybrid_scores

        high_rel_mask, _, title_mask = self._build_relevance_masks(cand, seed_row)
        cand["bonus"] = (
            high_rel_mask.astype(float) * float(bonus_high)
            + title_mask.astype(float) * float(bonus_title)
        )

        cand["final_score"] = cand["hybrid_score"] + cand["bonus"]
        cand = cand.sort_values("hybrid_score", ascending=False)

        if use_rerank and not cand.empty:
            top_n = min(max(1, int(rerank_top_n)), len(cand))
            ce_model = self._get_cross_encoder()

            if ce_model is not None and top_n > 0:
                top_cand = cand.head(top_n).copy()
                pairs = [(query_norm, str(doc)) for doc in top_cand["doc"].tolist()]

                try:
                    rerank_raw = np.asarray(ce_model.predict(pairs)).ravel()
                    rerank_norm = _minmax(rerank_raw)
                    top_cand["rerank_score"] = rerank_norm
                    top_cand["final_score"] = (
                        float(alpha) * top_cand["rerank_score"]
                        + (1.0 - float(alpha)) * top_cand["hybrid_score"]
                        + top_cand["bonus"]
                    )
                    cand.loc[top_cand.index, "final_score"] = top_cand["final_score"]
                except Exception:
                    pass

        cand = cand.sort_values("final_score", ascending=False)
        cand = self._apply_diversity(cand, k, max_per_company)

        if cand.empty:
            return pd.DataFrame(
                columns=[
                    "job_title",
                    "company_name",
                    "location",
                    "seniority_level",
                    "employment_type",
                    "industry",
                    "score",
                    "explain_keywords",
                    "applied_filters",
                    "orig_row_id",
                ]
            )

        cand = cand.head(k).copy()
        cand["score"] = cand["final_score"]
        cand["explain_keywords"] = [
            self._explain_overlap(query_norm, doc) for doc in cand["doc"].tolist()
        ]
        cand["applied_filters"] = "; ".join(applied) if applied else "none"

        return cand[
            [
                "job_title",
                "company_name",
                "location",
                "seniority_level",
                "employment_type",
                "industry",
                "score",
                "explain_keywords",
                "applied_filters",
                "orig_row_id",
            ]
        ].reset_index(drop=True)


if __name__ == "__main__":
    rec = HybridRecommender()
    print(rec.recommend("machine learning engineer remote", k=5, use_rerank=True))
