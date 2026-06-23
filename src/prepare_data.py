import re
import shutil
from typing import List, Dict

import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    CLEANED_PATH,
    CLEANED_PKL_PATH,
    DATA_XLSX,
    INPUT_XLSX,
    ensure_dirs,
)

REQUIRED_COLUMNS: List[str] = [
    "job_title",
    "company_name",
    "location",
    "hiring_status",
    "date",
    "seniority_level",
    "job_function",
    "employment_type",
    "industry",
]

NOISE_TOKENS = {
    "full",
    "fulltime",
    "part",
    "parttime",
    "remote",
    "hybrid",
    "onsite",
    "on",
    "site",
    "on-site",
    "freelance",
    "intern",
    "internship",
    "contract",
    "temporary",
}

WHITESPACE_RE = re.compile(r"\s+")

ABBREV_MAP: Dict[str, str] = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "swe": "software engineer",
    "sde": "software engineer",
    "ds": "data scientist",
    "de": "data engineer",
    "qa": "quality assurance",
    "pm": "product manager",
    "sr": "senior",
    "jr": "junior",
    "devops": "dev ops",
    "mle": "machine learning engineer",
}

TITLE_CLEAN_RE = re.compile(r"[\[\]\(\)\{\}<>]|[|•·]|—|–|_")
MF_D_RE = re.compile(r"\b(m/f/d|m-f-d|f/m/d|f-m-d)\b", flags=re.IGNORECASE)


def _clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = WHITESPACE_RE.sub(" ", text)
    return text


def _normalize_abbrevs(text: str) -> str:
    tokens = re.split(r"[^a-z0-9]+", text.lower())
    out = []
    for t in tokens:
        if not t:
            continue
        out.append(ABBREV_MAP.get(t, t))
    return " ".join(out)


def _normalize_title(title: str) -> str:
    title = _clean_text(title)
    title = MF_D_RE.sub(" ", title)
    title = TITLE_CLEAN_RE.sub(" ", title)
    title = re.sub(r"\s+", " ", title).strip()
    title = _normalize_abbrevs(title)
    title = re.sub(r"\s+", " ", title).strip()
    return title


def _is_noisy_title(title: str) -> bool:
    if not title:
        return True
    title = _clean_text(title)
    if len(title) < 3:
        return True
    tokens = re.split(r"[^a-z0-9]+", title.lower())
    tokens = [t for t in tokens if t]
    if not tokens:
        return True
    if all(t in NOISE_TOKENS for t in tokens):
        return True
    return False


def _save_parquet_compat(df: pd.DataFrame, parquet_path, pickle_path) -> str:
    try:
        df.to_parquet(parquet_path, index=False)
        return str(parquet_path)
    except Exception:
        df.to_pickle(pickle_path)
        return str(pickle_path)


def main() -> None:
    ensure_dirs()

    if not INPUT_XLSX.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_XLSX}")

    DATA_XLSX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(INPUT_XLSX, DATA_XLSX)

    df = pd.read_excel(INPUT_XLSX)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    df = df.reset_index().rename(columns={"index": "orig_row_id"})

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].map(_clean_text)

    # Strong title normalization
    df["job_title"] = df["job_title"].map(_normalize_title)

    # Lowercase helper columns
    df["job_title_lc"] = df["job_title"].str.lower()
    df["company_lc"] = df["company_name"].str.lower()
    df["location_lc"] = df["location"].str.lower()
    df["employment_lc"] = df["employment_type"].str.lower()
    df["seniority_lc"] = df["seniority_level"].str.lower()
    df["industry_lc"] = df["industry"].str.lower()
    df["job_function_lc"] = df["job_function"].str.lower()

    before = len(df)
    df = df[~df["job_title"].map(_is_noisy_title)].copy()
    df = df.reset_index(drop=True)
    after = len(df)

    # DOC with title boost (repeat 2x)
    df["doc"] = (
        (df["job_title"] + " " + df["job_title"])
        + " "
        + df["company_name"]
        + " "
        + df["location"]
        + " "
        + df["seniority_level"]
        + " "
        + df["job_function"]
        + " "
        + df["employment_type"]
        + " "
        + df["industry"]
    )
    df["doc"] = (
        df["doc"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = _save_parquet_compat(df, CLEANED_PATH, CLEANED_PKL_PATH)

    print("Prepare data complete")
    print(f"Rows before cleaning: {before}")
    print(f"Rows after cleaning:  {after}")
    print(f"Cleaned data saved:   {saved_path}")


if __name__ == "__main__":
    main()
