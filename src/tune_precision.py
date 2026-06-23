import itertools
import math
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, RANDOM_STATE
from src.recommend import HybridRecommender

GRID_CANDIDATE_K = [250, 500, 1000]
GRID_RERANK_TOP_N = [50, 100, 200]
GRID_ALPHA = [0.5, 0.7, 0.9]
GRID_BONUS_HIGH = [0.05, 0.1, 0.2]
GRID_BONUS_TITLE = [0.2, 0.4]

# CPU-friendly default for a large grid.
TUNE_SAMPLES = 120


def _grade_relevance(seed: pd.Series, cand: pd.Series) -> int:
    if seed["job_title_lc"] == cand["job_title_lc"]:
        return 3
    if (
        seed["job_function_lc"] == cand["job_function_lc"]
        or seed["industry_lc"] == cand["industry_lc"]
    ):
        return 2
    if (
        seed["seniority_lc"] == cand["seniority_lc"]
        or seed["employment_lc"] == cand["employment_lc"]
    ):
        return 1
    return 0


def _precision_at_k(rels: List[int], k: int = 10) -> float:
    rels = rels[:k] + [0] * max(0, k - len(rels))
    return sum(1 for r in rels if r >= 2) / k


def _ndcg_at_k(rels: List[int], k: int = 10) -> float:
    rels = rels[:k] + [0] * max(0, k - len(rels))

    def dcg(vals: List[int]) -> float:
        return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(vals))

    dcg_val = dcg(rels)
    idcg_val = dcg(sorted(rels, reverse=True))
    return dcg_val / idcg_val if idcg_val > 0 else 0.0


def _evaluate_config(
    rec: HybridRecommender,
    df: pd.DataFrame,
    sample_indices: np.ndarray,
    candidate_k: int,
    rerank_top_n: int,
    alpha: float,
    bonus_high: float,
    bonus_title: float,
) -> Tuple[float, float, float, float]:
    prec_scores: List[float] = []
    ndcg_scores: List[float] = []

    for idx in sample_indices:
        seed = df.iloc[int(idx)]
        query = str(seed["job_title"]).strip()
        if not query:
            continue

        seed_orig = int(seed["orig_row_id"])

        result = rec.recommend(
            query=query,
            k=10,
            max_per_company=2,
            use_filters=False,
            semantic_candidates=min(candidate_k, len(df)),
            use_rerank=True,
            seed_row=seed,
            exclude_orig_row_id=seed_orig,
            rerank_top_n=rerank_top_n,
            alpha=alpha,
            bonus_high=bonus_high,
            bonus_title=bonus_title,
        )

        rels: List[int] = []
        for _, row in result.iterrows():
            try:
                orig_row_id = int(row["orig_row_id"])
            except Exception:
                continue

            if orig_row_id == seed_orig:
                continue
            if orig_row_id < 0 or orig_row_id >= len(df):
                continue

            cand = df.iloc[orig_row_id]
            rels.append(_grade_relevance(seed, cand))

        prec_scores.append(_precision_at_k(rels, k=10))
        ndcg_scores.append(_ndcg_at_k(rels, k=10))

    if not prec_scores:
        return 0.0, 0.0, 0.0, 0.0

    return (
        float(np.mean(prec_scores)),
        float(np.std(prec_scores)),
        float(np.mean(ndcg_scores)),
        float(np.std(ndcg_scores)),
    )


def main() -> None:
    rec = HybridRecommender()
    if rec.df.empty:
        print("No data available for tuning.")
        return

    # Keep row addressing consistent with recommendation output.
    df = rec.df.reset_index(drop=True).copy()
    df["orig_row_id"] = df.index.astype(int)
    rec.df = df

    rng = np.random.default_rng(RANDOM_STATE)
    n_samples = min(TUNE_SAMPLES, len(df))
    sample_indices = rng.choice(len(df), size=n_samples, replace=False)

    combos = list(
        itertools.product(
            GRID_CANDIDATE_K,
            GRID_RERANK_TOP_N,
            GRID_ALPHA,
            GRID_BONUS_HIGH,
            GRID_BONUS_TITLE,
        )
    )

    rows: List[Dict[str, float]] = []

    for i, (candidate_k, rerank_top_n, alpha, bonus_high, bonus_title) in enumerate(combos, start=1):
        candidate_k = min(int(candidate_k), len(df))
        rerank_top_n = min(int(rerank_top_n), candidate_k)

        p_mean, p_std, n_mean, n_std = _evaluate_config(
            rec=rec,
            df=df,
            sample_indices=sample_indices,
            candidate_k=candidate_k,
            rerank_top_n=rerank_top_n,
            alpha=float(alpha),
            bonus_high=float(bonus_high),
            bonus_title=float(bonus_title),
        )

        rows.append(
            {
                "candidate_k": candidate_k,
                "rerank_top_n": rerank_top_n,
                "alpha": float(alpha),
                "bonus_high": float(bonus_high),
                "bonus_title": float(bonus_title),
                "seeds": int(n_samples),
                "precision_at_10_mean": p_mean,
                "precision_at_10_std": p_std,
                "ndcg_at_10_mean": n_mean,
                "ndcg_at_10_std": n_std,
            }
        )

        print(
            f"[{i}/{len(combos)}] "
            f"cand={candidate_k} rerank_top_n={rerank_top_n} alpha={alpha} "
            f"bonus_high={bonus_high} bonus_title={bonus_title} "
            f"-> P@10={p_mean:.4f} nDCG@10={n_mean:.4f}"
        )

    result_df = pd.DataFrame(rows)
    result_df = result_df.sort_values(
        ["precision_at_10_mean", "ndcg_at_10_mean"], ascending=False
    ).reset_index(drop=True)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / "tuning_precision.csv"
    result_df.to_csv(out_path, index=False)

    best = result_df.iloc[0]
    print("\nBest config (sorted by Precision@10 then nDCG@10):")
    print(best.to_dict())
    print(f"Saved tuning table: {out_path}")


if __name__ == "__main__":
    main()
