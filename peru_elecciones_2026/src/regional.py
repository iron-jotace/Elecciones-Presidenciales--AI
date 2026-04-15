# src/regional.py

import pandas as pd

MACROREGION_MAP = {
    "Lima/Callao": ["LIMA", "CALLAO"],
    "Norte": ["TUMBES", "PIURA", "LAMBAYEQUE", "LA LIBERTAD",
              "CAJAMARCA", "AMAZONAS", "SAN MARTIN"],
    "Centro": ["ANCASH", "HUANUCO", "PASCO", "JUNIN",
               "HUANCAVELICA", "AYACUCHO", "ICA"],
    "Sur":    ["AREQUIPA", "MOQUEGUA", "TACNA", "PUNO", "CUSCO",
               "APURIMAC"],
    "Oriente":["LORETO", "UCAYALI", "MADRE DE DIOS"]
}

# Regional poll data from Datum Apr-06 official PDF (verified figures)
# Format: {macroregion: {candidate: pct}}
REGIONAL_DATA = {
    "Lima/Callao": {
        "Keiko Fujimori":      16.3,
        "Carlos Álvarez":      11.7,
        "Rafael López Aliaga": 14.9,
        "Jorge Nieto":          9.2,
        "Ricardo Belmont":      5.3,
        "Roberto Sánchez":      2.0,
        "Alfonso López-Chau":   2.8,
    },
    "Norte": {
        "Keiko Fujimori":      17.7,
        "Carlos Álvarez":      11.1,
        "Rafael López Aliaga":  6.3,
        "Jorge Nieto":          4.9,
        "Ricardo Belmont":      3.5,
        "Roberto Sánchez":      7.0,
        "Alfonso López-Chau":   3.4,
    },
    "Centro": {
        "Keiko Fujimori":      10.3,
        "Carlos Álvarez":       8.0,
        "Rafael López Aliaga":  9.1,
        "Jorge Nieto":          4.1,
        "Ricardo Belmont":      9.5,
        "Roberto Sánchez":     10.5,
        "Alfonso López-Chau":   9.9,
    },
    "Sur": {
        "Keiko Fujimori":       7.3,
        "Carlos Álvarez":       8.2,
        "Rafael López Aliaga":  8.6,
        "Jorge Nieto":          4.2,
        "Ricardo Belmont":      6.1,
        "Roberto Sánchez":      5.1,
        "Alfonso López-Chau":   8.0,
    },
    "Oriente": {
        "Keiko Fujimori":      17.7,
        "Carlos Álvarez":      15.8,
        "Rafael López Aliaga":  4.1,
        "Jorge Nieto":          2.6,
        "Ricardo Belmont":      5.1,
        "Roberto Sánchez":      2.5,
        "Alfonso López-Chau":   2.8,
    },
}

CANDIDATE_COLORS = {
    "Keiko Fujimori":      "#FF6B35",
    "Carlos Álvarez":      "#4ECDC4",
    "Rafael López Aliaga": "#2E4057",
    "Jorge Nieto":         "#A8DADC",
    "Ricardo Belmont":     "#E63946",
    "Roberto Sánchez":     "#457B9D",
    "Alfonso López-Chau":  "#6A994E",
}


def get_region_leader(region: str) -> tuple:
    data = REGIONAL_DATA[region]
    leader = max(data, key=data.get)
    return leader, data[leader]


def build_regional_df() -> pd.DataFrame:
    rows = []
    for region, candidates in REGIONAL_DATA.items():
        leader, pct = get_region_leader(region)
        for dept in MACROREGION_MAP[region]:
            rows.append({
                "departamento": dept,
                "macroregion":  region,
                "leader":       leader,
                "leader_pct":   pct,
                "color":        CANDIDATE_COLORS.get(leader, "#999999"),
                "tooltip":      f"{region}: {leader} ({pct}%)",
            })
    return pd.DataFrame(rows)


def build_regional_table() -> pd.DataFrame:
    rows = []
    for region, candidates in REGIONAL_DATA.items():
        sorted_c = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
        leader, leader_pct = sorted_c[0]
        second, second_pct = sorted_c[1]
        rows.append({
            "Macroregión": region,
            "Líder":       leader,
            "Pct líder":   f"{leader_pct}%",
            "2º lugar":    second,
            "Pct 2º":      f"{second_pct}%",
            "Margen":      f"{leader_pct - second_pct:.1f} pts",
        })
    return pd.DataFrame(rows)
