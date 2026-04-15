# src/monte_carlo.py

import numpy as np
import pandas as pd
from collections import Counter
from src.normalizer import run as load
from src.features import build_features

N_SIMS = 50_000
SEED   = 42


def sigma(row) -> float:
    return 0.6 * row["std_dev"] + 0.4 * row["avg_margin_err"]


def simulate(features_df: pd.DataFrame, n_sims: int = N_SIMS, undecided_pressure: float = 0.0) -> dict:
    rng        = np.random.default_rng(SEED)
    candidates = features_df.index.tolist()
    means      = features_df["weighted_avg"].values
    sigmas     = features_df.apply(sigma, axis=1).values

    # 1. Undecided pressure: inflate all sigmas proportionally
    undecided_factor = 1 + (undecided_pressure / 100) * 0.5
    sigmas = sigmas * undecided_factor

    # 2. Top-2 proximity boost: candidates within 4pts of 2nd-place threshold
    sorted_means  = np.sort(means)[::-1]
    threshold_2nd = sorted_means[1] if len(sorted_means) >= 2 else 0.0
    proximity_mask = np.abs(means - threshold_2nd) <= 4.0
    sigmas[proximity_mask] *= 1.2

    draws = rng.normal(means, sigmas, size=(n_sims, len(candidates)))
    draws = np.clip(draws, 0, 100)
    draws = draws / draws.sum(axis=1, keepdims=True) * 100

    ranks      = np.argsort(-draws, axis=1)
    rank1_idx  = ranks[:, 0]
    top2_idx   = ranks[:, :2]

    prob_rank1 = {c: float((rank1_idx == i).mean()) for i, c in enumerate(candidates)}
    prob_top2  = {c: float((top2_idx == i).any(axis=1).mean()) for i, c in enumerate(candidates)}

    pairs = [tuple(sorted([candidates[top2_idx[s, 0]], candidates[top2_idx[s, 1]]])) for s in range(n_sims)]
    runoff_pairs = Counter(pairs).most_common(10)

    return {"prob_rank1": prob_rank1, "prob_top2": prob_top2, "runoff_pairs": runoff_pairs}


def results_df(features_df: pd.DataFrame, mc_dict: dict) -> pd.DataFrame:
    df = features_df[["weighted_avg", "std_dev", "momentum", "fragility"]].copy()
    df["prob_rank1"] = df.index.map(mc_dict["prob_rank1"])
    df["prob_top2"]  = df.index.map(mc_dict["prob_top2"])
    return df.sort_values("prob_top2", ascending=False)


def run(data_path: str) -> dict:
    _, df      = load(data_path)
    features   = build_features(df)
    feat_df    = features["candidates"]
    mc         = simulate(feat_df, undecided_pressure=features["undecided"])
    return {
        "results_df":    results_df(feat_df, mc),
        "runoff_pairs":  mc["runoff_pairs"],
        "hhi":           features["hhi"],
        "undecided":     features["undecided"],
        "n_sims":        N_SIMS,
        "raw_features":  feat_df,
    }


def simulate_runoff(candidate_a: str, candidate_b: str,
                    results_df: pd.DataFrame,
                    ceiling_df: pd.DataFrame,
                    trends_df: pd.DataFrame) -> dict:
    """
    Estimates runoff win probability for a head-to-head matchup.
    Combines 4 existing signals into a single runoff score per candidate.
    """
    def get(df, candidate, col, default=0.0):
        try:
            val = float(df.loc[candidate, col])
            return default if (val != val) else val  # catches NaN
        except:
            return default

    scores = {}
    for c in [candidate_a, candidate_b]:
        avg       = get(results_df, c, "weighted_avg")
        ceiling   = get(ceiling_df, c, "theoretical_ceiling")
        delta     = get(trends_df,  c, "delta")
        fragility = get(results_df, c, "fragility")

        # Runoff score: poll strength + room to grow - fragility penalty + momentum
        score = (avg * 0.35) + (ceiling * 0.35) + (delta * 1.5) - (fragility * 10)
        scores[c] = round(score, 4)

    scores = {c: 0.001 if (v != v or v <= 0) else v
              for c, v in scores.items()}

    total = sum(scores.values())
    probs = {c: round(v / total, 4) for c, v in scores.items()}

    return {
        "candidate_a": candidate_a,
        "candidate_b": candidate_b,
        "prob_a": probs[candidate_a],
        "prob_b": probs[candidate_b],
        "score_a": scores[candidate_a],
        "score_b": scores[candidate_b],
        "signals": {
            c: {
                "weighted_avg":        get(results_df, c, "weighted_avg"),
                "theoretical_ceiling": get(ceiling_df, c, "theoretical_ceiling"),
                "antivoto_pct":        get(ceiling_df, c, "antivoto_pct"),
                "antivoto_risk":       ceiling_df.loc[c, "antivoto_risk"] if c in ceiling_df.index else "n/d",
                "delta":               get(trends_df,  c, "delta"),
                "direction":           trends_df.loc[c, "direction"] if c in trends_df.index else "→ Estable",
                "fragility":           get(results_df, c, "fragility"),
            }
            for c in [candidate_a, candidate_b]
        }
    }


if __name__ == "__main__":
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "data", "polls", "encuestas_base.json")
    out  = run(path)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(out["results_df"].to_string())
    print("\nTop 5 runoff pairs:")
    for pair, count in out["runoff_pairs"][:5]:
        print(f"  {pair[0]} vs {pair[1]}: {count/N_SIMS:.1%}")
