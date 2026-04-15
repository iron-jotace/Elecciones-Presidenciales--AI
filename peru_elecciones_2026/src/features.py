# src/features.py

import numpy as np
import pandas as pd
from src.normalizer import run

DATA_PATH = "data/polls/encuestas_base.json"


def weighted_avg(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["candidate"] != "Otros"]
    def _agg(g):
        w = g["weight"]
        return pd.Series({
            "weighted_avg":  np.average(g["pct"], weights=w),
            "raw_avg":       g["pct"].mean(),
            "std_dev":       g["pct"].std(ddof=0),
            "n_polls":       len(g),
            "avg_margin_err": g["margin_error"].mean(),
            "avg_undecided": g["undecided_pct"].mean(),
        })
    return df.groupby("candidate").apply(_agg, include_groups=False).sort_values("weighted_avg", ascending=False)


def momentum(df: pd.DataFrame) -> pd.Series:
    df = df[df["candidate"] != "Otros"].copy()
    df["days"] = pd.to_datetime(df["pub_date"]).map(lambda d: d.toordinal())
    def _slope(g):
        if len(g) < 2:
            return 0.0
        x = g["days"].values
        y = g["pct"].values
        return float(np.polyfit(x - x.mean(), y, 1)[0])
    return df.groupby("candidate").apply(_slope, include_groups=False).rename("momentum")


def fragility(feat: pd.DataFrame) -> pd.Series:
    raw = feat["std_dev"] / feat["weighted_avg"].replace(0, np.nan)
    return (raw / raw.max()).fillna(0.0).rename("fragility")


def top2_distance(feat: pd.DataFrame) -> pd.Series:
    avgs = feat["weighted_avg"].sort_values(ascending=False)
    threshold = avgs.iloc[1] if len(avgs) >= 2 else 0.0
    return (feat["weighted_avg"] - threshold).rename("top2_distance")


def hhi(feat: pd.DataFrame) -> float:
    shares = feat["weighted_avg"] / feat["weighted_avg"].sum()
    return float((shares ** 2).sum())


def undecided_pressure(df: pd.DataFrame) -> float:
    recent = df.sort_values("pub_date").groupby("pollster").last()
    return float(recent["undecided_pct"].mean())


def build_features(df: pd.DataFrame) -> dict:
    feat = weighted_avg(df)
    feat["momentum"]     = momentum(df)
    feat["fragility"]    = fragility(feat)
    feat["top2_distance"] = top2_distance(feat)
    return {
        "candidates": feat.sort_values("weighted_avg", ascending=False),
        "hhi":        hhi(feat),
        "undecided":  undecided_pressure(df),
    }


if __name__ == "__main__":
    import os
    path = os.path.join(os.path.dirname(__file__), "..", DATA_PATH)
    _, df = run(path)
    out = build_features(df)
    pd.set_option("display.float_format", "{:.2f}".format)
    print(out["candidates"].to_string())
    print(f"\nHHI: {out['hhi']:.4f}")
    print(f"Undecided pressure: {out['undecided']:.2f}%")
