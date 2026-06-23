import math
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE
from src.recommend import (
    BONUS_HIGH,
    BONUS_TITLE,
    DEFAULT_CANDIDATES,
    RERANK_ALPHA,
    RERANK_TOP_N,
    HybridRecommender,
)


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


def _stats(values: List[float]) -> Tuple[float, float]:
    return float(np.mean(values)), float(np.std(values))


def _compute_rels(
    rec: HybridRecommender,
    df: pd.DataFrame,
    seed: pd.Series,
    query: str,
    use_rerank: bool,
    candidate_k: int,
    rerank_top_n: int,
    alpha: float,
    bonus_high: float,
    bonus_title: float,
    k: int = 10,
) -> List[int]:
    seed_orig = int(seed["orig_row_id"])

    result = rec.recommend(
        query=query,
        k=k,
        use_filters=False,
        use_rerank=use_rerank,
        semantic_candidates=candidate_k,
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

    return rels


def main() -> None:
    rec = HybridRecommender()

    if rec.df.empty:
        print("Evaluation complete")
        print("No data available for evaluation.")
        return

    # Keep evaluation indexing safe and explicit:
    # orig_row_id equals row index, so df.iloc[orig_row_id] is always valid.
    df = rec.df.reset_index(drop=True).copy()
    df["orig_row_id"] = df.index.astype(int)
    rec.df = df

    rng = np.random.default_rng(RANDOM_STATE)
    n_samples = min(250, len(df))
    sample_indices = rng.choice(len(df), size=n_samples, replace=False)

    candidate_k = min(DEFAULT_CANDIDATES, len(df))
    rerank_top_n = min(RERANK_TOP_N, candidate_k)

    baseline_prec: List[float] = []
    baseline_ndcg: List[float] = []
    rerank_prec: List[float] = []
    rerank_ndcg: List[float] = []

    for idx in sample_indices:
        seed = df.iloc[int(idx)]
        query = str(seed["job_title"]).strip()
        if not query:
            continue

        base_rels = _compute_rels(
            rec=rec,
            df=df,
            seed=seed,
            query=query,
            use_rerank=False,
            candidate_k=candidate_k,
            rerank_top_n=rerank_top_n,
            alpha=RERANK_ALPHA,
            bonus_high=BONUS_HIGH,
            bonus_title=BONUS_TITLE,
            k=10,
        )
        rerank_rels = _compute_rels(
            rec=rec,
            df=df,
            seed=seed,
            query=query,
            use_rerank=True,
            candidate_k=candidate_k,
            rerank_top_n=rerank_top_n,
            alpha=RERANK_ALPHA,
            bonus_high=BONUS_HIGH,
            bonus_title=BONUS_TITLE,
            k=10,
        )

        baseline_prec.append(_precision_at_k(base_rels, k=10))
        baseline_ndcg.append(_ndcg_at_k(base_rels, k=10))
        rerank_prec.append(_precision_at_k(rerank_rels, k=10))
        rerank_ndcg.append(_ndcg_at_k(rerank_rels, k=10))

    if not baseline_prec:
        print("No valid samples were evaluated.")
        return

    bp_mean, bp_std = _stats(baseline_prec)
    bn_mean, bn_std = _stats(baseline_ndcg)
    rp_mean, rp_std = _stats(rerank_prec)
    rn_mean, rn_std = _stats(rerank_ndcg)

    print("Evaluation mode: relevance-aware candidate prioritization + optional rerank")
    print(f"Seeds evaluated: {len(baseline_prec)}")
    print(f"Candidate size: {candidate_k}")
    print(f"Rerank top N: {rerank_top_n}")
    print(f"alpha: {RERANK_ALPHA} | BONUS_HIGH: {BONUS_HIGH} | BONUS_TITLE: {BONUS_TITLE}")

    print("\nBaseline (no rerank):")
    print(f"Precision@10 = {bp_mean:.4f} +/- {bp_std:.4f}")
    print(f"nDCG@10      = {bn_mean:.4f} +/- {bn_std:.4f}")

    print("\nReranked (cross-encoder):")
    print(f"Precision@10 = {rp_mean:.4f} +/- {rp_std:.4f}")
    print(f"nDCG@10      = {rn_mean:.4f} +/- {rn_std:.4f}")

    print("\nDelta (rerank - baseline):")
    print(f"Precision@10 delta = {rp_mean - bp_mean:.4f}")
    print(f"nDCG@10 delta      = {rn_mean - bn_mean:.4f}")

    print("\nRelevance scheme:")
    print("3 = same job_title")
    print("2 = same job_function OR same industry")
    print("1 = same seniority_level OR same employment_type")
    print("0 = otherwise")


if __name__ == "__main__":
    main()
