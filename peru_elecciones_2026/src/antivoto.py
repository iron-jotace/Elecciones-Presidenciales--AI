# src/antivoto.py

import pandas as pd


def load_antivoto(polls: list[dict]) -> pd.DataFrame:
    rows = []
    for p in polls:
        if not isinstance(p.get("antivoto"), list):
            continue
        for entry in p["antivoto"]:
            rows.append({
                "candidate":             entry["name"],
                "antivoto_pct":          entry["pct"],
                "pollster":              p["pollster"],
                "antivoto_source_type":  entry.get("antivoto_source_type", "contextual"),
            })
    if not rows:
        return pd.DataFrame(columns=["candidate", "antivoto_pct", "pollster", "antivoto_source_type"])
    df = pd.DataFrame(rows)
    return df.groupby("candidate", as_index=False).agg(
        antivoto_pct=("antivoto_pct", "mean"),
        antivoto_source_type=("antivoto_source_type", "first"),
    )


def compute_ceiling(features_df: pd.DataFrame, antivoto_df: pd.DataFrame) -> pd.DataFrame:
    df = features_df[["weighted_avg"]].copy().reset_index()
    df = df.merge(antivoto_df[["candidate", "antivoto_pct", "antivoto_source_type"]],
                  on="candidate", how="left")

    def _quality(src):
        if src == "published_poll":
            return "oficial"
        if src == "manual_estimate":
            return "estimado"
        return "contextual"

    df["antivoto_data_quality"] = df["antivoto_source_type"].apply(
        lambda x: _quality(x) if pd.notna(x) else "contextual"
    )
    df["theoretical_ceiling"] = (100 - df["antivoto_pct"]).where(df["antivoto_pct"].notna())
    df["ceiling_gap"] = (df["theoretical_ceiling"] - df["weighted_avg"]).where(df["theoretical_ceiling"].notna())

    def _risk(pct):
        if pd.isna(pct):
            return "—"
        if pct > 35:
            return "alto"
        if pct > 20:
            return "medio"
        return "bajo"

    df["antivoto_risk"] = df["antivoto_pct"].apply(_risk)
    return df.sort_values("antivoto_pct", ascending=False, na_position="last").reset_index(drop=True)


def antivoto_summary(ceiling_df: pd.DataFrame) -> str:
    known = ceiling_df.dropna(subset=["antivoto_pct"])
    if known.empty:
        return "No hay datos de antivoto disponibles para este análisis."

    highest = known.iloc[0]
    most_gap = known.loc[known["ceiling_gap"].idxmax()] if known["ceiling_gap"].notna().any() else None
    alto_risk = known[known["antivoto_risk"] == "alto"]["candidate"].tolist()
    high_prob = ceiling_df.nlargest(2, "weighted_avg")["candidate"].tolist() if "weighted_avg" in ceiling_df else []
    vulnerable = [c for c in high_prob if c in alto_risk]

    lines = []
    lines.append(
        f"{highest['candidate']} concentra el antivoto más alto del campo ({highest['antivoto_pct']:.0f}%), "
        f"lo que limita severamente su viabilidad en balotaje aunque pueda liderar la primera vuelta."
    )
    if most_gap is not None:
        lines.append(
            f"{most_gap['candidate']} presenta el mayor margen de crecimiento teórico "
            f"({most_gap['ceiling_gap']:.1f} puntos), lo que lo posiciona bien para una segunda vuelta competitiva."
        )
    if vulnerable:
        names = " y ".join(vulnerable)
        lines.append(
            f"{names} muestra{'n' if len(vulnerable) > 1 else ''} antivoto alto (>35%) — "
            f"viabilidad en primera vuelta no garantiza capacidad de ganar el balotaje."
        )
    medio = known[known["antivoto_risk"] == "medio"]["candidate"].tolist()
    if medio:
        lines.append(
            f"Candidatos con antivoto medio ({', '.join(medio)}) tienen restricciones moderadas "
            f"pero mayor flexibilidad para capturar votos en segunda vuelta."
        )
    lines.append(
        "Nota: todas las cifras de antivoto son estimaciones contextuales históricas, "
        "no mediciones directas de estas encuestas — deben interpretarse con cautela."
    )
    return " ".join(lines[:5])
