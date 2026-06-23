import math
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, ARTIFACTS_DIR
from src.recommend import HybridRecommender


def _minmax(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    min_v = scores.min()
    max_v = scores.max()
    if max_v - min_v < 1e-12:
        return np.zeros_like(scores)
    return (scores - min_v) / (max_v - min_v)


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


def _eval_once(
    rec: HybridRecommender,
    n_samples: int,
    candidate_k: int,
    w_sem: float,
    w_lex: float,
) -> Tuple[float, float, float, float]:
    df = rec.df
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indices = rng.choice(len(df), size=n_samples, replace=False)

    prec_scores = []
    ndcg_scores = []

    for idx in sample_indices:
        seed = df.iloc[idx]
        query_norm = str(seed["job_title"]).lower().strip()

        q_tfidf = rec.tfidf.transform([query_norm])
        q_sem = rec.sbert.encode([query_norm], normalize_embeddings=True)

        cand_idx = rec.nn.kneighbors(q_sem, n_neighbors=candidate_k, return_distance=False)[0]
        cand_idx = cand_idx[cand_idx != idx]  # remove self

        if cand_idx.size == 0:
            prec_scores.append(0.0)
            ndcg_scores.append(0.0)
            continue

        lexical = (rec.X_tfidf[cand_idx] @ q_tfidf.T).toarray().ravel()
        semantic_scores = (rec.X_sem[cand_idx] @ q_sem.T).ravel()

        lex_norm = _minmax(lexical)
        sem_norm = _minmax(semantic_scores)
        scores = w_sem * sem_norm + w_lex * lex_norm

        order = np.argsort(-scores)
        top_idx = cand_idx[order][:10]

        rels: List[int] = []
        for j in top_idx:
            cand = df.iloc[int(j)]
            rels.append(_grade_relevance(seed, cand))

        prec_scores.append(_precision_at_k(rels, k=10))
        ndcg_scores.append(_ndcg_at_k(rels, k=10))

    return (
        float(np.mean(prec_scores)),
        float(np.std(prec_scores)),
        float(np.mean(ndcg_scores)),
        float(np.std(ndcg_scores)),
    )


def main() -> None:
    rec = HybridRecommender()
    df = rec.df
    if df.empty:
        print("Evaluation complete")
        print("No data available for evaluation.")
        return

    n_samples = min(250, len(df))
    candidates_grid = [80, 150, 250]
    weights_grid = [(0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6)]

    rows = []
    for cand_k in candidates_grid:
        cand_k = min(cand_k, len(df))
        for w_sem, w_lex in weights_grid:
            p_mean, p_std, n_mean, n_std = _eval_once(rec, n_samples, cand_k, w_sem, w_lex)
            rows.append({
                "seeds": n_samples,
                "candidate_k": cand_k,
                "w_sem": w_sem,
                "w_lex": w_lex,
                "Precision@10_mean": p_mean,
                "Precision@10_std": p_std,
                "nDCG@10_mean": n_mean,
                "nDCG@10_std": n_std,
            })
            print(f"[cand={cand_k} w_sem={w_sem} w_lex={w_lex}] "
                  f"P@10={p_mean:.4f} nDCG@10={n_mean:.4f}")

    res = pd.DataFrame(rows).sort_values(["nDCG@10_mean", "Precision@10_mean"], ascending=False)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = ARTIFACTS_DIR / "tuning_results.csv"
    res.to_csv(out_csv, index=False)

    best = res.iloc[0].to_dict()

    print("\nBest setting:")
    print(best)
    print("\nSaved:", out_csv)
    print("\nRelevance scheme:")
    print("3 = same job_title")
    print("2 = same job_function OR same industry")
    print("1 = same seniority_level OR same employment_type")
    print("0 = otherwise")


if __name__ == "__main__":
    main()
