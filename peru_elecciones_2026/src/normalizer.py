# src/normalizer.py

import json
import math
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import POLL_HALF_LIFE_DAYS, POLLSTER_WEIGHTS, POLL_TYPE_WEIGHTS
from datetime import date
import pandas as pd

HALF_LIFE = POLL_HALF_LIFE_DAYS

# voto_valido weight not in config (not used in current polls) — keep local
POLL_TYPE_WEIGHTS = {**POLL_TYPE_WEIGHTS, "voto_valido": 0.95}

ALIAS_MAP = {
    "Keiko Fujimori":      ["keiko", "fujimori"],
    "Rafael López Aliaga": ["lopez aliaga", "rla"],
    "Ricardo Belmont":     ["belmont", "ricardo belmont"],
    "Carlos Álvarez":      ["alvarez"],
    "Martín Vizcarra":     ["vizcarra"],
    "Ollanta Humala":      ["humala"],
    "César Acuña":         ["acuña", "cesar acuña", "acuna", "cesar acuna"],
    "Roberto Sánchez":     ["sanchez", "roberto sanchez", "sánchez"],
    "Jorge Nieto":         ["nieto", "jorge nieto"],
    "Alfonso López-Chau":  ["lopez chau", "lopez-chau", "chau", "alfonso lopez chau"],
    "Otros":               ["otros", "other"],
}


def load_polls(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def normalize_candidate_name(raw: str) -> str:
    normalized = raw.strip().lower()
    for canonical, aliases in ALIAS_MAP.items():
        if normalized == canonical.lower() or normalized in aliases:
            return canonical
    return raw.strip()


def recency_weight(pub_date: str, ref: str = "2026-04-10") -> float:
    delta = (date.fromisoformat(ref) - date.fromisoformat(pub_date)).days
    return math.exp(-math.log(2) * delta / HALF_LIFE)


def normalize_poll(poll: dict) -> dict:
    w_pollster  = POLLSTER_WEIGHTS.get(poll["pollster"], 0.85)
    w_recency   = recency_weight(poll["publication_date"])
    w_size      = min(poll["sample_size"] / 1200, 1.0)
    w_poll_type = POLL_TYPE_WEIGHTS.get(poll.get("poll_type", "intencion_voto"), 1.00)
    poll = poll.copy()
    poll["_weight_pollster"]  = w_pollster
    poll["_weight_recency"]   = w_recency
    poll["_weight_size"]      = w_size
    poll["_weight_combined"]  = w_pollster * w_recency * w_size * w_poll_type
    return poll


def build_df(polls: list[dict]) -> pd.DataFrame:
    rows = []
    for p in polls:
        np_ = normalize_poll(p)
        if "antivoto" not in np_:
            np_["antivoto"] = []
        for c in p["candidates"]:
            rows.append({
                "pollster":       np_["pollster"],
                "pub_date":       np_["publication_date"],
                "poll_type":      np_["poll_type"],
                "candidate":      normalize_candidate_name(c["name"]),
                "pct":            c["pct"],
                "undecided_pct":  np_["undecided_pct"],
                "blank_null_pct": np_["blank_null_pct"],
                "margin_error":   np_["margin_of_error"],
                "sample_size":    np_["sample_size"],
                "weight":         np_["_weight_combined"],
            })
    return pd.DataFrame(rows)


def run(path: str) -> tuple[list[dict], pd.DataFrame]:
    polls = load_polls(path)
    normalized = [normalize_poll(p) for p in polls]
    df = build_df(polls)
    return normalized, df


if __name__ == "__main__":
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "data", "polls", "encuestas_base.json")
    polls, df = run(path)
    raw_polls = load_polls(path)
    dates = sorted(p["publication_date"] for p in raw_polls)
    candidates = sorted(df[df["candidate"] != "Otros"]["candidate"].unique())
    polls_with_antivoto = sum(1 for p in raw_polls if isinstance(p.get("antivoto"), list) and p["antivoto"])
    print(f"Total polls loaded   : {len(raw_polls)}")
    print(f"Date range           : {dates[0]} → {dates[-1]}")
    print(f"Candidates (excl. Otros): {', '.join(candidates)}")
    print(f"Polls with antivoto  : {polls_with_antivoto}")
