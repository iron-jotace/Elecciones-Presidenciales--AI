# src/trends.py

import pandas as pd
import numpy as np


def compute_trends(df: pd.DataFrame) -> pd.DataFrame:
    data = df[df["candidate"] != "Otros"].copy()
    data = data.sort_values("pub_date")
    rows = []
    for candidate, grp in data.groupby("candidate"):
        grp = grp.sort_values("pub_date")
        first_pct = grp.iloc[0]["pct"]
        last_pct  = grp.iloc[-1]["pct"]
        delta     = last_pct - first_pct
        n         = len(grp)
        if delta > 1.0:
            direction = "↑ Subiendo"
        elif delta < -1.0:
            direction = "↓ Bajando"
        else:
            direction = "→ Estable"
        if n < 3:
            confidence = "baja"
        elif n == 3:
            confidence = "media"
        else:
            confidence = "alta"
        rows.append({
            "candidate":        candidate,
            "first_pct":        first_pct,
            "last_pct":         last_pct,
            "delta":            delta,
            "direction":        direction,
            "n_datapoints":     n,
            "trend_confidence": confidence,
        })
    return pd.DataFrame(rows).set_index("candidate").sort_values("delta", ascending=False)


def peak_detection(df: pd.DataFrame) -> pd.DataFrame:
    data = df[df["candidate"] != "Otros"].copy()
    data = data.sort_values("pub_date")
    rows = []
    for candidate, grp in data.groupby("candidate"):
        grp       = grp.sort_values("pub_date")
        peak_idx  = grp["pct"].idxmax()
        peak_pct  = grp.loc[peak_idx, "pct"]
        peak_date = grp.loc[peak_idx, "pub_date"]
        last_pct  = grp.iloc[-1]["pct"]
        rows.append({
            "candidate":     candidate,
            "peak_pct":      peak_pct,
            "peak_date":     peak_date,
            "last_pct":      last_pct,
            "pct_from_peak": last_pct - peak_pct,
        })
    return pd.DataFrame(rows).set_index("candidate").sort_values("pct_from_peak")


def trend_summary(trends_df: pd.DataFrame, peaks_df: pd.DataFrame) -> str:
    n_polls  = trends_df["n_datapoints"].max()
    first    = trends_df.reset_index().merge(
        peaks_df.reset_index()[["candidate", "peak_date"]], on="candidate", how="left"
    )
    # date range from the underlying data via peaks (peak_date is a poll date)
    all_dates = peaks_df["peak_date"].tolist()

    riser = trends_df["delta"].idxmax()
    faller = trends_df["delta"].idxmin()
    riser_delta  = trends_df.loc[riser,  "delta"]
    faller_delta = trends_df.loc[faller, "delta"]

    at_peak  = peaks_df[peaks_df["pct_from_peak"] >= -0.5].index.tolist() if not peaks_df.empty else []
    fell_most = peaks_df["pct_from_peak"].idxmin()
    fell_val  = peaks_df.loc[fell_most, "pct_from_peak"]

    sentences = []
    sentences.append(
        f"{riser} es el candidato con mayor momentum positivo, subiendo {riser_delta:+.1f} puntos "
        f"desde su primera medición hasta la más reciente."
    )
    sentences.append(
        f"{faller} registra la caída más pronunciada ({faller_delta:+.1f} pts), "
        f"lo que sugiere pérdida de tracción en el tramo final de campaña."
    )
    if at_peak:
        names = ", ".join(at_peak)
        sentences.append(
            f"{names} se encuentran en o cerca de su máximo histórico registrado en estas encuestas."
        )
    sentences.append(
        f"{fell_most} es quien más ha caído desde su pico ({fell_val:+.1f} pts), "
        f"indicando posible volatilidad o transferencia de voto."
    )

    # date range: use pub_date col from trends_df if available, else approximate
    try:
        first_date = peaks_df["peak_date"].min()
        last_date  = peaks_df["peak_date"].max()
    except Exception:
        first_date = last_date = "—"

    sentences.append(
        f"Tendencias basadas en {n_polls} encuestas entre {first_date} y {last_date}. "
        f"Señales direccionales — no proyecciones estadísticas robustas."
    )
    return " ".join(sentences[:5])


if __name__ == "__main__":
    from normalizer import run
    from pathlib import Path
    _, df = run(Path("../data/polls/encuestas_base.json"))
    trends = compute_trends(df)
    peaks  = peak_detection(df)
    print(trends[["first_pct", "last_pct", "delta", "direction", "trend_confidence"]])
    print()
    print(peaks)
