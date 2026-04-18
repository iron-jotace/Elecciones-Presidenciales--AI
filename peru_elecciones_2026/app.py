# app.py

from dotenv import load_dotenv
load_dotenv()

import os
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.monte_carlo import run as mc_run, simulate_runoff
from src.normalizer import run as load, load_polls as _load_polls
from src.predictor import run as predict
from src.antivoto import load_antivoto, compute_ceiling, antivoto_summary as make_antivoto_summary
from src.trends import compute_trends, peak_detection, trend_summary
import json
from datetime import datetime
from src.regional import build_regional_df, build_regional_table, REGIONAL_DATA, CANDIDATE_COLORS
from src.onpe_scraper import fetch_onpe_data, parse_candidates, parse_totales, build_regional_projection, fetch_all_regional as _fetch_all_regional
from streamlit_autorefresh import st_autorefresh
from config import (
    ANCLA_RESULTS, SNAPSHOT_THRESHOLD_PP,
    ONPE_CACHE_TTL_SECONDS, REGIONAL_CACHE_TTL_SECONDS,
)

SNAPSHOTS_FILE = "data/context/onpe_snapshots.json"
ANCLA = ANCLA_RESULTS


def save_snapshot(onpe_candidates, pct_actas):
    from datetime import datetime
    import json, os

    aliaga  = next((c for c in onpe_candidates if "LÓPEZ ALIAGA" in c["name"]), {})
    sanchez = next((c for c in onpe_candidates if "SANCHEZ"      in c["name"]), {})
    keiko   = next((c for c in onpe_candidates if "FUJIMORI"     in c["name"]), {})

    snapshot = {
        "hora":   datetime.now().strftime("%H:%M"),
        "actas":  round(pct_actas, 2),
        "keiko":  round(keiko.get("pct_validos", 0), 3),
        "rla":    round(aliaga.get("pct_validos", 0), 3),
        "sanchez":round(sanchez.get("pct_validos", 0), 3),
        "gap":    round(
            aliaga.get("pct_validos", 0) - sanchez.get("pct_validos", 0), 3
        ),
    }

    # Load existing snapshots from disk
    if os.path.exists(SNAPSHOTS_FILE):
        with open(SNAPSHOTS_FILE, "r") as f:
            snapshots = json.load(f)
    else:
        snapshots = []

    # Only save if actas advanced >= SNAPSHOT_THRESHOLD_PP
    if not snapshots or abs(snapshot["actas"] - snapshots[-1]["actas"]) >= SNAPSHOT_THRESHOLD_PP:
        snapshots.append(snapshot)
        os.makedirs(os.path.dirname(SNAPSHOTS_FILE), exist_ok=True)
        with open(SNAPSHOTS_FILE, "w") as f:
            json.dump(snapshots, f, ensure_ascii=False, indent=2)


@st.cache_data(ttl=ONPE_CACHE_TTL_SECONDS)
def cached_fetch_onpe_data():
    return fetch_onpe_data()


@st.cache_data(ttl=REGIONAL_CACHE_TTL_SECONDS)
def fetch_all_regional():
    return _fetch_all_regional()


REGIONAL_CANDIDATE_COLORS = {
    "Keiko Fujimori":      "#BF0D3E",
    "Rafael López Aliaga": "#1a2e4a",
    "Roberto Sánchez":     "#2196F3",
    "Jorge Nieto":         "#00a86b",
    "Ricardo Belmont":     "#f0a500",
    "Alfonso López-Chau":  "#9C27B0",
}

CANDIDATE_COLS = ["Keiko", "López Aliaga", "Nieto", "Belmont", "Sánchez", "López-Chau"]

COL_TO_CANDIDATE = {
    "Keiko":         "Keiko Fujimori",
    "López Aliaga":  "Rafael López Aliaga",
    "Nieto":         "Jorge Nieto",
    "Belmont":       "Ricardo Belmont",
    "Sánchez":       "Roberto Sánchez",
    "López-Chau":    "Alfonso López-Chau",
}


def regional_table_html(df: pd.DataFrame) -> str:
    headers = ["Region", "Lider", "Lider %"] + CANDIDATE_COLS
    header_cells = "".join([
        f'<th style="background:#1a2e4a;color:#fff;'
        f'font-family:DM Mono,monospace;font-size:0.72rem;'
        f'letter-spacing:0.06em;text-transform:uppercase;'
        f'padding:10px 14px;text-align:left;white-space:nowrap;">{col}</th>'
        for col in headers
    ])
    rows_html = ""
    for i, (_, row) in enumerate(df.iterrows()):
        bg           = "#f8f9fb" if i % 2 == 0 else "#ffffff"
        leader       = row.get("Lider", "")
        leader_color = REGIONAL_CANDIDATE_COLORS.get(leader, "#1a2e4a")
        max_val      = max([row.get(c, 0) for c in CANDIDATE_COLS])

        cells = (
            f'<td style="padding:9px 14px;border-bottom:1px solid #e0e6f0;'
            f'font-size:0.85rem;font-weight:500;">{row.get("Region", "")}</td>'
        )
        cells += (
            f'<td style="padding:9px 14px;border-bottom:1px solid #e0e6f0;">'
            f'<span style="background:{leader_color}20;color:{leader_color};'
            f'font-size:0.78rem;font-weight:600;padding:3px 8px;'
            f'border-radius:4px;white-space:nowrap;">{leader}</span></td>'
        )
        cells += (
            f'<td style="padding:9px 14px;border-bottom:1px solid #e0e6f0;'
            f'font-family:DM Mono,monospace;font-size:0.85rem;'
            f'font-weight:700;color:{leader_color};">'
            f'{row.get("Lider %", 0)}</td>'
        )
        for col in CANDIDATE_COLS:
            val       = row.get(col, 0)
            candidate = COL_TO_CANDIDATE.get(col, "")
            col_color = REGIONAL_CANDIDATE_COLORS.get(candidate, "#1a2e4a")
            is_max    = val == max_val and val > 0
            style = (
                f"padding:9px 14px;border-bottom:1px solid #e0e6f0;"
                f"font-family:DM Mono,monospace;font-size:0.85rem;"
            )
            if is_max:
                style += f"font-weight:700;color:{col_color};background:{col_color}12;"
            else:
                style += "color:#6b7a99;"
            cells += f'<td style="{style}">{val}</td>'

        rows_html += f'<tr style="background:{bg};">{cells}</tr>'

    return (
        f'<div style="border:1px solid #e0e6f0;border-radius:8px;'
        f'overflow:hidden;margin-bottom:8px;overflow-x:auto;">'
        f'<table style="width:100%;border-collapse:collapse;'
        f'font-family:DM Sans,sans-serif;">'
        f'<thead><tr>{header_cells}</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        f'</table></div>'
    )


def styled_table(df: pd.DataFrame, highlight_rows: dict = None) -> str:
    """
    Renders a DataFrame as a styled HTML table with unified design.
    highlight_rows: dict of {row_index: border_color}
    """
    header_cells = "".join([
        f'<th style="background:#1a2e4a;color:#fff;font-family:DM Mono,monospace;'
        f'font-size:0.72rem;letter-spacing:0.06em;text-transform:uppercase;'
        f'padding:10px 14px;text-align:left;white-space:nowrap;">{col}</th>'
        for col in df.columns
    ])

    rows_html = ""
    for i, (_, row) in enumerate(df.iterrows()):
        bg = "#f8f9fb" if i % 2 == 0 else "#ffffff"
        border = ""
        if highlight_rows and i in highlight_rows:
            border = f"border-left:4px solid {highlight_rows[i]};"

        cells = "".join([
            f'<td style="padding:9px 14px;border-bottom:1px solid #e0e6f0;'
            f'color:#1a2e4a;font-size:0.85rem;">{val}</td>'
            for val in row.values
        ])
        rows_html += f'<tr style="background:{bg};{border}">{cells}</tr>'

    return (
        '<div style="border:1px solid #e0e6f0;border-radius:8px;'
        'overflow:hidden;margin-bottom:8px;">'
        '<table style="width:100%;border-collapse:collapse;'
        'font-family:DM Sans,sans-serif;">'
        f'<thead><tr>{header_cells}</tr></thead>'
        f'<tbody>{rows_html}</tbody>'
        '</table></div>'
    )


def metric_card(label: str, value: str, color: str = "#1a2e4a"):
    st.markdown(f"""
    <div style="background:#fff;border:1px solid #e0e6f0;
                border-left:4px solid {color};border-radius:8px;
                padding:16px 20px;box-shadow:0 1px 3px rgba(0,0,0,0.06);
                margin-bottom:8px;">
        <div style="font-family:DM Mono,monospace;font-size:0.72rem;
                    color:#6b7a99;text-transform:uppercase;
                    letter-spacing:0.06em;margin-bottom:4px;">{label}</div>
        <div style="font-size:1.8rem;font-weight:700;color:#1a2e4a;">{value}</div>
    </div>
    """, unsafe_allow_html=True)


DATA_PATH = "data/polls/encuestas_base.json"
CIERRE_PATH = "data/context/cierre_primera_vuelta.json"

with open(CIERRE_PATH, encoding="utf-8") as _f:
    _cierre = json.load(_f)

st.set_page_config(page_title="Peru 2026 — Electoral Intelligence", layout="wide")

st.markdown("""
<style>
/* Font */
html, body, [class*="css"] {
    font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
}

/* Hide Streamlit default header/footer */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Main background */
.main { background-color: #f8f9fb; }

/* App title */
h1 {
    color: #1a2e4a;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.5px;
    border-bottom: 3px solid #BF0D3E;
    padding-bottom: 0.4rem;
    margin-bottom: 0.2rem;
}

/* Subheaders */
h2, h3 {
    color: #1a2e4a;
    font-weight: 600;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 2px solid #e0e4ea;
}
.stTabs [data-baseweb="tab"] {
    color: #4a5568;
    font-size: 0.85rem;
    font-weight: 500;
    padding: 8px 16px;
    border-radius: 4px 4px 0 0;
}
.stTabs [aria-selected="true"] {
    background-color: #ffffff;
    color: #1a2e4a;
    font-weight: 700;
    border-bottom: 3px solid #BF0D3E;
}

/* METRIC CARDS — unified */
[data-testid="metric-container"] {
    background: #ffffff;
    border: 1px solid #e0e6f0;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
[data-testid="metric-container"] label {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #6b7a99;
}
[data-testid="metric-container"] [data-testid="metric-value"] {
    font-size: 1.8rem;
    font-weight: 700;
    color: #1a2e4a;
}

/* Warning banner */
.stAlert {
    border-radius: 6px;
    border-left: 4px solid #BF0D3E;
    background-color: #fff8f8;
    font-size: 0.85rem;
}

/* DATAFRAMES — unified */
[data-testid="stDataFrame"] {
    border: 1px solid #e0e6f0;
    border-radius: 8px;
    overflow: hidden;
    font-size: 0.85rem;
}
[data-testid="stDataFrame"] table {
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stDataFrame"] th {
    background-color: #1a2e4a !important;
    color: #ffffff !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 10px 12px !important;
}
[data-testid="stDataFrame"] td {
    padding: 9px 12px !important;
    border-bottom: 1px solid #e0e6f0 !important;
    color: #1a2e4a;
}
[data-testid="stDataFrame"] tr:nth-child(even) td {
    background-color: #f8f9fb !important;
}
[data-testid="stDataFrame"] tr:hover td {
    background-color: #eff3ff !important;
}

/* Buttons */
.stButton > button {
    background-color: #1a2e4a;
    color: white;
    border: none;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 0.5rem 1.2rem;
    transition: background-color 0.2s;
}
.stButton > button:hover {
    background-color: #BF0D3E;
}

/* Selectbox */
.stSelectbox > div > div {
    border-color: #e0e4ea;
    border-radius: 6px;
}

/* Captions */
.stCaption {
    color: #718096;
    font-size: 0.78rem;
}

/* Expander */
.streamlit-expanderHeader {
    font-weight: 600;
    color: #1a2e4a;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def get_engine_outputs():
    return mc_run(DATA_PATH)

@st.cache_data
def get_polls_df():
    _, df = load(DATA_PATH)
    return df

out    = get_engine_outputs()
df_raw = get_polls_df()
res    = out["results_df"].reset_index()
pairs  = out["runoff_pairs"]

_polls        = _load_polls(DATA_PATH)
_antivoto_df  = load_antivoto(_polls)
_ceiling_df   = compute_ceiling(out["results_df"], _antivoto_df)
_antivoto_sum = make_antivoto_summary(_ceiling_df)

trends_df  = compute_trends(df_raw)
peaks_df   = peak_detection(df_raw)
t_summary  = trend_summary(trends_df, peaks_df)

st.markdown("""
<div style="padding: 1.5rem 0 1rem 0;">
    <h1 style="margin-bottom:0.2rem;">Peru Elecciones 2026 — Intelligence Engine</h1>
    <p style="color:#718096; font-size:0.85rem; margin:0;">
        Primera Vuelta · 12 Abril 2026 · Agregación de encuestas + proyección anclada
    </p>
</div>
""", unsafe_allow_html=True)
st.warning(
    "Proyecciones basadas en encuestas disponibles al 6 Apr 2026. "
    "No representan resultado oficial. "
    "Conteos rápidos verificados como ancla — "
    "no predice ganadores. La incertidumbre real es mayor que cualquier número aquí mostrado."
)

t_onpe, t_cierre, t_mapa, t_balotaje, t_postmortem, t_anomalias, t5 = st.tabs(["Resultados ONPE", "Cierre 1ª Vuelta", "Mapa Regional", "Simulador Balotaje", "Post-mortem", "📊 Análisis de Anomalías", "Fuentes"])

# ── Tab ONPE: Resultados oficiales ────────────────────────────────────────────
with t_onpe:
    if not st.session_state.get("onpe_frozen", False):
        st_autorefresh(interval=300000, key="onpe_refresh")
    st.subheader("Resultados oficiales ONPE — Primera Vuelta 2026")

    _onpe_raw = cached_fetch_onpe_data()
    if _onpe_raw.get("_fallback"):
        st.warning("⚠️ Usando último snapshot válido — API de ONPE no disponible")
    _onpe_totales = parse_totales(_onpe_raw.get("totales", {}))
    _onpe_candidates = parse_candidates(_onpe_raw.get("participantes", {}))

    pct = _onpe_totales["pct_contabilizadas"]
    save_snapshot(_onpe_candidates, pct)

    # ── Freeze detection ──────────────────────────────────────────────────────
    _frozen = pct >= 99.5
    if _frozen:
        st.session_state["onpe_frozen"] = True
        st.error(
            "Conteo ONPE prácticamente cerrado — "
            "resultado sujeto a resolución JNE"
        )

    raw_ts = _onpe_totales.get("ultima_actualizacion", "")
    try:
        ts = datetime.fromtimestamp(int(str(raw_ts)[:10]))
        ultima = ts.strftime("%d/%m/%Y %H:%M")
    except:
        ultima = str(raw_ts)

    oa, ob, oc = st.columns(3)
    with oa:
        metric_card("Actas contabilizadas", f"{pct:.2f}%", "#1a2e4a")
    with ob:
        metric_card("Actas procesadas", f"{_onpe_totales['actas_contabilizadas']:,} / {_onpe_totales['actas_total']:,}", "#1a2e4a")
    with oc:
        metric_card("Última actualización", ultima or "—", "#6b7a99")
    st.progress(min(pct / 100, 1.0), text=f"{pct:.2f}% de actas contabilizadas")


    if _onpe_candidates:
        _EXCLUDE_PARTIES = {"VOTOS EN BLANCO", "VOTOS NULOS", ""}
        top10 = [c for c in _onpe_candidates if c.get("party", "") not in _EXCLUDE_PARTIES][:10]
        _onpe_df = pd.DataFrame(top10)[["name", "party", "votos", "pct_validos", "pct_emitidos"]]
        _onpe_df.columns = ["Candidato", "Partido", "Votos", "% Válidos", "% Emitidos"]
        _estado_label = "CLASIFICADO" if pct >= 99.5 else "Provisional"
        _onpe_df.insert(0, "Estado", [_estado_label if i < 2 else "" for i in range(len(_onpe_df))])
        _onpe_df["Votos"] = _onpe_df["Votos"].apply(lambda x: f"{x:,}".replace(",", "."))
        _onpe_df["% Válidos"] = _onpe_df["% Válidos"].apply(lambda x: f"{x:.2f}%")
        _onpe_df["% Emitidos"] = _onpe_df["% Emitidos"].apply(lambda x: f"{x:.2f}%")

        st.markdown(styled_table(_onpe_df, highlight_rows={0: "#BF0D3E", 1: "#1a2e4a"}), unsafe_allow_html=True)
        st.caption("Los dos primeros candidatos clasifican a segunda vuelta.")

    # ── JEE tracker ──────────────────────────────────────────────────────────
    _enviadas_jee   = _onpe_totales.get("enviadas_jee", 0)
    _pct_jee        = _onpe_totales.get("actas_enviadas_jee_pct", 0.0)
    metric_card(
        "Actas en revisión JNE",
        f"{_enviadas_jee:,} ({_pct_jee:.2f}%)".replace(",", "."),
        "#f0a500",
    )
    st.caption("No incluidas en proyección — requieren resolución del JNE")

    st.markdown("#### Resultados por región")
    st.info(
        "El desglose regional en tiempo real no está disponible vía API pública. "
        "Consulta el mapa interactivo oficial en resultadoelectoral.onpe.gob.pe"
    )
    st.markdown("[Ver mapa regional oficial →](https://resultadoelectoral.onpe.gob.pe/main/presidenciales)")

    if _frozen:
        pass  # banner already shown above
    elif pct < 70:
        st.warning("Resultados preliminares — menos del 70% de actas")
    elif pct < 95:
        st.info("Resultados avanzados — pendiente actas remotas y exterior")
    else:
        st.success("Resultados casi definitivos")

    st.caption(
        "Fuente: ONPE oficial — resultadoelectoral.onpe.gob.pe"
        + (" · Actualización desactivada — conteo cerrado" if _frozen
           else " · Actualización automática cada 5 minutos.")
    )

# ── Tab Cierre 1ª Vuelta ──────────────────────────────────────────────────────
with t_cierre:
    st.subheader("Cierre Primera Vuelta — 12 abril 2026")
    st.caption(f"Segunda vuelta: {_cierre['segunda_vuelta']} · "
               f"Clasificados: {' vs '.join(_cierre['clasificados'])}")

    # ── Sección 1: Métricas clasificados ──────────────────────────────────────
    st.markdown("### Candidatos clasificados a segunda vuelta")
    _datum   = {c["name"]: c for c in _cierre["resultados"]["datum_conteo_rapido"]["candidates"]}
    _ipsos   = {c["name"]: c for c in _cierre["resultados"]["ipsos_boca_urna"]["candidates"]}

    # Live ONPE data
    _onpe_raw_cierre = cached_fetch_onpe_data()
    if _onpe_raw_cierre.get("_fallback"):
        st.warning("⚠️ Usando último snapshot válido — API de ONPE no disponible")
    _onpe_live_candidates = parse_candidates(_onpe_raw_cierre.get("participantes", {}))
    _onpe_totales_cierre  = parse_totales(_onpe_raw_cierre.get("totales", {}))
    _pct_actas = _onpe_totales_cierre.get("pct_contabilizadas", 0)

    # ONPE API name → display name mapping
    _ONPE_NAME_MAP = {
        "KEIKO SOFIA FUJIMORI HIGUCHI":          "Keiko Fujimori",
        "RAFAEL BERNARDO LÓPEZ ALIAGA CAZORLA":  "Rafael López Aliaga",
        "JORGE NIETO MONTESINOS":                "Jorge Nieto",
        "RICARDO PABLO BELMONT CASSINELLI":      "Ricardo Belmont",
        "ROBERTO HELBERT SANCHEZ PALOMINO":      "Roberto Sánchez",
        "CARLOS GONSALO ALVAREZ LOAYZA":         "Carlos Álvarez",
    }
    # Build lookup by display name → pct_validos
    _onpe_live = {
        _ONPE_NAME_MAP[c["name"]]: c["pct_validos"]
        for c in _onpe_live_candidates
        if c["name"] in _ONPE_NAME_MAP
    }

    _CAND_COLOR = {
        "Keiko Fujimori":      "#BF0D3E",
        "Rafael López Aliaga": "#1a2e4a",
    }

    for _cand in _cierre["clasificados"]:
        _color = _CAND_COLOR.get(_cand, "#e0e6f0")
        with st.container():
            st.markdown(f"**{_cand}**")
            m1, m2, m3 = st.columns(3)
            _live_val = _onpe_live.get(_cand)
            _live_str = f"{_live_val:.2f}%" if _live_val is not None else "—"
            with m1:
                metric_card(f"ONPE oficial ({_pct_actas:.1f}% actas)", _live_str, _color)
            with m2:
                metric_card("Datum (conteo rápido)", f"{_datum.get(_cand, {}).get('pct', '—')}%", _color)
            with m3:
                metric_card("Ipsos (boca de urna)", f"{_ipsos.get(_cand, {}).get('pct', '—')}%", _color)

    # ── Sección 2: Tabla comparativa ──────────────────────────────────────────
    st.markdown("### Comparativa por fuente")
    _all_names = list(dict.fromkeys(
        [c["name"] for c in _cierre["resultados"]["datum_conteo_rapido"]["candidates"]]
    ))
    _IPSOS_OVERRIDE = {"Rafael López Aliaga": 11.3}
    _RESULTADO_LABELS = {"PASA": "CLASIFICADO", "eliminado": "No clasifica"}
    _comp_rows = []
    for _n in _all_names:
        if not _n:
            continue
        _ipsos_pct = _IPSOS_OVERRIDE.get(_n, _ipsos.get(_n, {}).get("pct", "—"))
        _resultado_raw = _datum.get(_n, {}).get("resultado", "eliminado")
        _live_onpe = _onpe_live.get(_n)
        _onpe_col_val = f"{_live_onpe:.2f}%" if _live_onpe is not None else "—"
        _comp_rows.append({
            "Candidato":    _n,
            f"ONPE {_pct_actas:.1f}%": _onpe_col_val,
            "Datum %":      _datum.get(_n, {}).get("pct", "—"),
            "Ipsos CR %":   _ipsos_pct,
            "Resultado":    _RESULTADO_LABELS.get(_resultado_raw, _resultado_raw),
        })

    _ROW_STYLE = {
        "Keiko Fujimori":    ("background:#fff0f0", "border-left:4px solid #BF0D3E"),
        "Rafael López Aliaga": ("background:#f0f4ff", "border-left:4px solid #1a2e4a"),
    }
    _onpe_col_header = f"ONPE {_pct_actas:.1f}%"
    _html_rows = []
    for _row in _comp_rows:
        _bg, _border = _ROW_STYLE.get(_row["Candidato"], ("background:#f8f9fb", ""))
        _row_style = f"{_bg};{_border}" if _border else _bg
        _resultado = _row["Resultado"]
        if _resultado == "CLASIFICADO":
            _res_html = f'<span style="color:#00a86b;font-weight:700">{_resultado}</span>'
        else:
            _res_html = f'<span style="color:#6b7a99">{_resultado}</span>'
        _html_rows.append(
            f'<tr style="{_row_style}">'
            f'<td style="padding:6px 10px">{_row["Candidato"]}</td>'
            f'<td style="padding:6px 10px;font-weight:700;color:#1a2e4a">{_row[_onpe_col_header]}</td>'
            f'<td style="padding:6px 10px;color:#BF0D3E">{_row["Datum %"]}</td>'
            f'<td style="padding:6px 10px;color:#b07800">{_row["Ipsos CR %"]}</td>'
            f'<td style="padding:6px 10px">{_res_html}</td>'
            f'</tr>'
        )
    _html_table = (
        '<table style="width:100%;border-collapse:collapse;font-size:0.88rem">'
        '<thead><tr style="background:#1a2e4a;color:#ffffff">'
        f'<th style="padding:7px 10px;text-align:left">Candidato</th>'
        f'<th style="padding:7px 10px;text-align:left">{_onpe_col_header}</th>'
        f'<th style="padding:7px 10px;text-align:left">Datum %</th>'
        f'<th style="padding:7px 10px;text-align:left">Ipsos CR %</th>'
        f'<th style="padding:7px 10px;text-align:left">Resultado</th>'
        '</tr></thead>'
        '<tbody>' + "".join(_html_rows) + '</tbody>'
        '</table>'
    )
    st.markdown(_html_table, unsafe_allow_html=True)
    st.caption("Ipsos: Conteo rápido Transparencia al 95.7% — "
               "empate técnico puestos 2-5 según declaración oficial de Henzler.")




# ── Tab Mapa Regional ─────────────────────────────────────────────────────────
with t_mapa:
    with st.spinner("Cargando datos regionales..."):
        regional_live = fetch_all_regional()

    with open("data/geo/peru_departamentos.geojson") as f:
        geojson = json.load(f)

    for feat in geojson["features"]:
        feat["properties"]["NOMBDEP"] = feat["properties"]["NOMBDEP"].upper()

    if not regional_live.empty:
        fig_map = px.choropleth(
            regional_live,
            geojson=geojson,
            locations="Departamento",
            featureidkey="properties.NOMBDEP",
            color="Lider",
            color_discrete_map=CANDIDATE_COLORS,
            hover_name="Region",
            hover_data={"Lider": True, "Lider %": True, "Departamento": False},
            labels={"Lider": "Candidato líder", "Lider %": "% votos válidos"},
            title=""
        )
        fig_map.update_geos(fitbounds="locations", visible=False, bgcolor="#f8f9fb")
        fig_map.update_layout(
            height=550,
            margin={"r": 0, "t": 0, "l": 0, "b": 0},
            paper_bgcolor="#f8f9fb",
            legend=dict(
                orientation="v",
                x=1.0,
                y=0.5,
                font=dict(size=14),
                title=dict(text="Candidato líder", font=dict(size=13)),
                bgcolor="rgba(255,255,255,0.9)",
                bordercolor="#e0e4ea",
                borderwidth=1,
            ),
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.warning("No se pudo cargar el mapa — datos regionales no disponibles.")

    st.subheader("Resultados por región — ONPE en tiempo real")
    st.caption("Datos oficiales ONPE. Actualización automática cada 5 minutos.")

    if not regional_live.empty:
        leader_counts = regional_live["Lider"].value_counts()
        cols = st.columns(len(leader_counts))
        for i, (candidate, count) in enumerate(leader_counts.items()):
            cols[i].metric("Regiones liderando", count, candidate)

        st.caption(f"Regiones cargadas: {len(regional_live)}")
        if st.button("🔄 Refrescar datos regionales"):
            st.cache_data.clear()
            st.rerun()
        regional_live_sorted = regional_live.sort_values(
            "Lider %", ascending=False
        ).reset_index(drop=True)
        st.markdown(regional_table_html(regional_live_sorted), unsafe_allow_html=True)
    else:
        st.warning("No se pudieron cargar datos regionales.")


# ── Tab Balotaje ──────────────────────────────────────────────────────────────
with t_balotaje:
    st.subheader("Simulador de Segunda Vuelta")
    st.info(
        "⚠️ Simulador exploratorio — no es un modelo probabilístico. "
        "Los porcentajes son estimaciones heurísticas basadas en "
        "datos ONPE actuales, techo teórico y antivoto. "
        "No interpretar como probabilidad de victoria."
    )
    st.caption("Selecciona dos candidatos y estima quién ganaría el balotaje "
               "combinando intención de voto, antivoto, tendencia y volatilidad.")

    # Live ONPE data
    _bal_raw        = cached_fetch_onpe_data()
    if _bal_raw.get("_fallback"):
        st.warning("⚠️ Usando último snapshot válido — API de ONPE no disponible")
    _bal_candidates = parse_candidates(_bal_raw.get("participantes", {}))
    _bal_totales    = parse_totales(_bal_raw.get("totales", {}))

    _ONPE_NAME_MAP_BAL = {
        "Keiko Fujimori":      "KEIKO SOFIA FUJIMORI HIGUCHI",
        "Rafael López Aliaga": "RAFAEL BERNARDO LÓPEZ ALIAGA CAZORLA",
        "Jorge Nieto":         "JORGE NIETO MONTESINOS",
        "Roberto Sánchez":     "ROBERTO HELBERT SANCHEZ PALOMINO",
    }

    def get_onpe_pct(candidate_name):
        api_name = _ONPE_NAME_MAP_BAL.get(candidate_name, "")
        for c in _bal_candidates:
            if c["name"] == api_name:
                return c["pct_validos"]
        return 0.0

    # Patch results_df: replace weighted_avg with live ONPE pct where available
    _results_live = out["results_df"].copy()
    for _cname in _results_live.index:
        _live_pct = get_onpe_pct(_cname)
        if _live_pct > 0:
            _results_live.loc[_cname, "weighted_avg"] = _live_pct

    _ceiling_indexed = _ceiling_df.set_index("candidate")
    RUNOFF_CANDIDATES = [
        "Keiko Fujimori",
        "Rafael López Aliaga",
        "Jorge Nieto",
        "Roberto Sánchez",
    ]
    candidate_list = RUNOFF_CANDIDATES

    col1, col2 = st.columns(2)
    with col1:
        a = st.selectbox("Candidato A", candidate_list, index=0)
    with col2:
        b = st.selectbox("Candidato B", candidate_list, index=1)

    _pct_actas_bal = _bal_totales.get("pct_contabilizadas", 0)
    st.caption(f"Basado en datos ONPE oficiales al {_pct_actas_bal:.1f}% de actas contabilizadas. Se actualiza cada 5 minutos.")

    if a == b:
        st.warning("Selecciona dos candidatos distintos.")
    else:
        runoff = simulate_runoff(a, b, _results_live, _ceiling_indexed, trends_df)

        # Heuristic score display
        st.markdown("---")
        m1, m2 = st.columns(2)
        m1.metric(a, f"{runoff['prob_a']:.1%}",
            delta=f"{'▲' if runoff['prob_a'] > 0.5 else '▼'} {'Escenario favorable' if runoff['prob_a'] > 0.5 else 'Escenario desfavorable'}",
            delta_color="normal" if runoff['prob_a'] > 0.5 else "inverse")
        m2.metric(b, f"{runoff['prob_b']:.1%}",
            delta=f"{'▲' if runoff['prob_b'] > 0.5 else '▼'} {'Escenario favorable' if runoff['prob_b'] > 0.5 else 'Escenario desfavorable'}",
            delta_color="normal" if runoff['prob_b'] > 0.5 else "inverse")

        # LLM runoff narrative
        sig = runoff["signals"]
        st.markdown("#### Análisis del escenario")
        api_key_input = os.environ.get("OPENAI_API_KEY", "")
        if st.button("Analizar este balotaje", key="runoff_btn"):
            if not api_key_input:
                st.error("API key no encontrada. Configura OPENAI_API_KEY en tu archivo .env")
            else:
                prompt = f"""
Eres un analista electoral senior. Analiza este escenario de balotaje
en Perú 2026 en 4-5 oraciones en español.

Candidatos: {a} vs {b}
Estimación heurística {a}: {runoff['prob_a']:.1%}
Estimación heurística {b}: {runoff['prob_b']:.1%}

Señales clave:
{a}: intención {sig[a]['weighted_avg']}%, antivoto {sig[a]['antivoto_pct']}%,
     techo {sig[a]['theoretical_ceiling']}%, tendencia {sig[a]['direction']}
{b}: intención {sig[b]['weighted_avg']}%, antivoto {sig[b]['antivoto_pct']}%,
     techo {sig[b]['theoretical_ceiling']}%, tendencia {sig[b]['direction']}

Sé directo, analítico y menciona el factor decisivo del balotaje.
No inventes datos. Razona solo sobre las señales proporcionadas.
"""
                from openai import OpenAI
                client = OpenAI(api_key=api_key_input)
                resp = client.chat.completions.create(
                    model="gpt-4o", max_tokens=400,
                    messages=[{"role": "user", "content": prompt}]
                )
                st.markdown(resp.choices[0].message.content)

        # Signal comparison table
        st.markdown("#### Señales comparadas")
        comparison = pd.DataFrame({
            "Señal": ["Intención de voto (%)", "Techo teórico (%)",
                      "Antivoto (%)", "Riesgo antivoto",
                      "Tendencia (delta)", "Dirección", "Fragilidad"],
            a: [sig[a]["weighted_avg"], sig[a]["theoretical_ceiling"],
                sig[a]["antivoto_pct"], sig[a]["antivoto_risk"],
                sig[a]["delta"], sig[a]["direction"], sig[a]["fragility"]],
            b: [sig[b]["weighted_avg"], sig[b]["theoretical_ceiling"],
                sig[b]["antivoto_pct"], sig[b]["antivoto_risk"],
                sig[b]["delta"], sig[b]["direction"], sig[b]["fragility"]],
        })
        comparison[a] = comparison[a].astype(str)
        comparison[b] = comparison[b].astype(str)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.info("Este simulador es una heurística exploratoria v1. "
                "No modela transferencias reales de voto ni coaliciones. "
                "Para segunda vuelta se rediseñará con modelo de transferencia específico.")

        st.caption("Estimaciones heurísticas combinando intención de voto, "
                   "antivoto, tendencia y fragilidad. No representan predicción oficial.")

# ── Tab Post-mortem ───────────────────────────────────────────────────────────
with t_postmortem:
    st.subheader("Análisis post-mortem")
    st.caption("Análisis generado por GPT-4o basado en resultados verificados y contexto metodológico.")

    api_key = os.environ.get("OPENAI_API_KEY", "")

    # Build live context before button
    _pm_raw          = cached_fetch_onpe_data()
    if _pm_raw.get("_fallback"):
        st.warning("⚠️ Usando último snapshot válido — API de ONPE no disponible")
    _pm_candidates   = parse_candidates(_pm_raw.get("participantes", {}))
    _pm_totales      = parse_totales(_pm_raw.get("totales", {}))
    _pm_pct_actas    = _pm_totales.get("pct_contabilizadas", 0)
    _pm_regional     = fetch_all_regional()
    save_snapshot(_pm_candidates, _pm_pct_actas)

    _datum_results = {
        "Keiko Fujimori":      16.8,
        "Rafael López Aliaga": 12.9,
        "Jorge Nieto":         11.6,
        "Ricardo Belmont":     10.1,
        "Roberto Sánchez":      9.4,
    }
    _onpe_map = {
        "KEIKO SOFIA FUJIMORI HIGUCHI":         "Keiko Fujimori",
        "RAFAEL BERNARDO LÓPEZ ALIAGA CAZORLA": "Rafael López Aliaga",
        "JORGE NIETO MONTESINOS":               "Jorge Nieto",
        "RICARDO PABLO BELMONT CASSINELLI":     "Ricardo Belmont",
        "ROBERTO HELBERT SANCHEZ PALOMINO":     "Roberto Sánchez",
    }
    _comparison_lines = []
    for c in _pm_candidates[:6]:
        if c["name"] not in _onpe_map:
            continue
        _short = _onpe_map[c["name"]]
        _datum_pct = _datum_results.get(_short, "N/D")
        _onpe_pct = c["pct_validos"]
        _diff = round(_onpe_pct - _datum_pct, 2) if isinstance(_datum_pct, float) else 0
        _arrow = "↑" if _diff > 0 else "↓" if _diff < 0 else "→"
        _comparison_lines.append(
            f"- {_short}: ONPE {_onpe_pct:.2f}% vs Datum {_datum_pct}% {_arrow}{abs(_diff):.2f}pts"
        )
    _comparison_block = "\n".join(_comparison_lines)

    _top6_onpe = "\n".join([
        f"- {_onpe_map.get(c['name'], c['name'])}: "
        f"{c['pct_validos']:.2f}% válidos ({c['votos']:,} votos)"
        for c in _pm_candidates[:6]
        if c["name"] in _onpe_map
    ])

    _keiko_regions   = len(_pm_regional[_pm_regional["Lider"] == "Keiko Fujimori"])
    _sanchez_regions = len(_pm_regional[_pm_regional["Lider"] == "Roberto Sánchez"])
    _aliaga_regions  = len(_pm_regional[_pm_regional["Lider"] == "Rafael López Aliaga"])

    _sanchez_top = _pm_regional.nlargest(3, "Sánchez")[["Region", "Sánchez"]].to_string(index=False)

    # Live math constraints — all from API, no hardcoded values
    _aliaga_data  = next((c for c in _pm_candidates if "LÓPEZ ALIAGA" in c["name"]), {})
    _sanchez_data = next((c for c in _pm_candidates if "SANCHEZ"      in c["name"]), {})

    _aliaga_votes  = _aliaga_data.get("votos", 0)
    _sanchez_votes = _sanchez_data.get("votos", 0)
    _aliaga_pct    = _aliaga_data.get("pct_validos", 0)
    _sanchez_pct   = _sanchez_data.get("pct_validos", 0)
    _gap_votes     = _aliaga_votes - _sanchez_votes
    _gap_pct       = round(_aliaga_pct - _sanchez_pct, 2)

    _total_so_far     = sum(c.get("votos", 0) for c in _pm_candidates if c.get("votos", 0) > 0)
    _estimated_total  = int(_total_so_far / (_pm_pct_actas / 100)) if _pm_pct_actas > 0 else 0
    _pending_votes    = _estimated_total - _total_so_far

    _sanchez_rural_avg      = round(_pm_regional["Sánchez"].mean(), 1)
    _aliaga_rural_avg       = round(_pm_regional["López Aliaga"].mean(), 1)
    _net_advantage_per_vote = round(_sanchez_rural_avg - _aliaga_rural_avg, 1)

    _math_block = (
        f"=== MATEMÁTICA EN TIEMPO REAL ===\n"
        f"Brecha actual: López Aliaga {_aliaga_votes:,} votos vs "
        f"Sánchez {_sanchez_votes:,} votos\n"
        f"Diferencia: {_gap_votes:,} votos ({_gap_pct:.2f} puntos)\n"
        f"Votos pendientes estimados: {_pending_votes:,}\n"
        f"Ventaja promedio Sánchez sobre López Aliaga en regiones: "
        f"{_net_advantage_per_vote:.1f} puntos\n"
        f"Para cerrar la brecha necesitaría mantener esa ventaja "
        f"en prácticamente TODOS los votos pendientes."
    )

    # ── Gap trend context (computed here for use in _system_context) ───────────
    import json, os
    if os.path.exists(SNAPSHOTS_FILE):
        with open(SNAPSHOTS_FILE, "r") as f:
            _snapshots = json.load(f)
    else:
        _snapshots = []
    if len(_snapshots) >= 2:
        _snap_gaps  = [s["gap"] for s in _snapshots]
        _snap_actas = [s["actas"] for s in _snapshots]
        _gap_deltas = [_snap_gaps[i] - _snap_gaps[i-1] for i in range(1, len(_snap_gaps))]
        _avg_delta  = sum(_gap_deltas) / len(_gap_deltas)
        _last_snap  = _snapshots[-1]
        _last_gap   = _snap_gaps[-1]
        _last_actas = _snap_actas[-1]
        _remaining  = 100.0 - _last_actas
        _steps_left = _remaining / max(abs(_snap_actas[-1] - _snap_actas[-2]), 0.01)
        _trend_dir  = "ampliándose" if _avg_delta > 0 else "cerrándose"

        # Proyección lineal pura
        _proj_lineal_rla = _last_snap["rla"]
        _proj_lineal_san = _last_snap["sanchez"]
        _proj_lineal_gap = round(_last_gap + _avg_delta * _steps_left, 2)

        # Proyección Opción D (ancla conteos rápidos)
        _actas_cont    = _last_actas / 100
        _actas_pend    = 1 - _actas_cont
        _proj_d_rla    = round(_last_snap["rla"]     * _actas_cont + ANCLA["rla"]     * _actas_pend, 2)
        _proj_d_san    = round(_last_snap["sanchez"] * _actas_cont + ANCLA["sanchez"] * _actas_pend, 2)
        _proj_d_gap    = round(_proj_d_rla - _proj_d_san, 2)

        gap_context = (
            f"\n=== TENDENCIA DE BRECHA (snapshots) ===\n"
            f"Snapshots disponibles: {len(_snapshots)}\n"
            f"Brecha en primer snapshot ({_snap_actas[0]:.1f}% actas): {_snap_gaps[0]:.2f} pts\n"
            f"Brecha actual ({_last_actas:.1f}% actas): {_last_gap:.2f} pts\n"
            f"Variación promedio por tramo: {_avg_delta:+.3f} pts\n"
            f"Tendencia: brecha se va {_trend_dir}\n"
            f"PROYECCIÓN GAP FINAL:\n"
            f"- Lineal pura: {_proj_lineal_gap:+.2f}pts (no recomendada — ignora ancla)\n"
            f"- Opción D (Datum×0.6 + Ipsos×0.4): {_proj_d_gap:+.2f}pts (recomendada)\n"
            f"RLA proyectado final: {_proj_d_rla:.2f}%\n"
            f"Sánchez proyectado final: {_proj_d_san:.2f}%\n"
        )
    else:
        _proj_lineal_gap = _proj_lineal_rla = _proj_lineal_san = None
        _proj_d_gap = _proj_d_rla = _proj_d_san = None
        gap_context = "\n(Insuficientes snapshots para proyección de tendencia)\n"

    if st.button("Generar análisis post-mortem", key="postmortem_btn"):
        with st.spinner("Analizando resultados y generando post-mortem..."):
            try:
                from openai import OpenAI
                client = OpenAI(api_key=api_key)

                prompt = f"""
Eres un analista electoral senior. Produce un análisis de cierre
de la Primera Vuelta Peru 2026 basado EXCLUSIVAMENTE en los datos
proporcionados. No inventes datos. Sé directo y analítico.

=== RESULTADOS: ONPE {_pm_pct_actas:.1f}% vs DATUM CR 100% ===
{_comparison_block}
Clasificados confirmados: Keiko Fujimori y Rafael López Aliaga
Segunda vuelta: 7 de junio de 2026

=== MAPA REGIONAL ===
Regiones liderando:
- Keiko Fujimori: {_keiko_regions} regiones (norte, costa, oriente)
- Roberto Sánchez: {_sanchez_regions} regiones (sur andino profundo)
- Rafael López Aliaga: {_aliaga_regions} región (Lima)

Fortalezas de Sánchez por región:
{_sanchez_top}

=== ANÁLISIS URBANO-RURAL (Transparencia/Ipsos CR 95.7%) ===
- Sánchez: 7.9% urbano vs 33.8% rural (+25.9 pts)
- López Aliaga: 13.1% urbano vs 3.0% rural (-10.1 pts)
- Keiko: 17.4% urbano vs 15.9% rural (equilibrada)

=== VOTO EXTRANJERO ===
- López Aliaga: 26.9% en diáspora (+14 pts vs nacional)
- Sánchez: 2.0% en diáspora (-7.4 pts vs nacional)

Produce el análisis en español con estas 4 secciones exactas:

## 1. Veredicto de primera vuelta
Quién pasa, por qué, con qué solidez. Datos concretos.

## 2. La historia del mapa regional
Qué nos dice la geografía electoral.
Por qué Sánchez gana muchas regiones pero no pasa.
La paradoja del sur andino: porcentajes altos, votos escasos.

## 3. El fenómeno Sánchez
Su voto rural oculto. Por qué las encuestas fallaron.
Por qué Ipsos lo puso segundo y Datum no.
Su techo estructural a nivel nacional.

## 4. Proyección hacia segunda vuelta
Keiko vs López Aliaga el 7 de junio.
Transferencia de votos de Nieto, Sánchez, Belmont.
El antivoto de Keiko (54%) como factor determinante.
Una frase de cierre contundente.

Máximo 500 palabras. Sin elogios. Directo al dato.
"""

                response = client.chat.completions.create(
                    model="gpt-4o",
                    max_tokens=900,
                    messages=[
                        {
                            "role": "system",
                            "content": "Eres un analista electoral senior especializado en modelos probabilísticos y sistemas electorales latinoamericanos. Produces análisis rigurosos, directos y metodológicamente sólidos."
                        },
                        {"role": "user", "content": prompt}
                    ]
                )

                postmortem_text = response.choices[0].message.content
                st.session_state["postmortem"] = postmortem_text

            except Exception as e:
                st.error(f"Error: {e}")

    if st.session_state.get("postmortem"):
        st.markdown(st.session_state["postmortem"])
        st.caption("Generado por GPT-4o — basado en datos verificados de Datum, Transparencia/Ipsos y ONPE.")

    # ── Gap trend table + projection ──────────────────────────────────────────
    st.divider()
    st.subheader("Evolución de la brecha")

    if os.path.exists(SNAPSHOTS_FILE):
        with open(SNAPSHOTS_FILE, "r") as f:
            _snapshots_ui = json.load(f)
    else:
        _snapshots_ui = []
    if len(_snapshots_ui) >= 2:
        import pandas as _pd_snap
        snap_df = _pd_snap.DataFrame(_snapshots_ui)
        snap_df_display = snap_df[["hora", "actas", "keiko", "rla", "sanchez", "gap"]].copy()
        snap_df_display.columns = ["Hora", "Actas %", "Keiko %", "RLA %", "Sánchez %", "Brecha RLA-Sánchez"]
        snap_df_display = snap_df_display.round(2)

        st.markdown(styled_table(snap_df_display), unsafe_allow_html=True)

        # Perfil del último tramo
        _last_s  = _snapshots_ui[-1]
        _prev_s  = _snapshots_ui[-2]
        _tramo_keiko  = round(_last_s["keiko"]  - _prev_s["keiko"],  2)
        _tramo_rla    = round(_last_s["rla"]    - _prev_s["rla"],    2)
        _tramo_sanchez= round(_last_s["sanchez"]- _prev_s["sanchez"],2)

        if _tramo_sanchez > _tramo_rla + 1:
            _perfil_color = "#2d6a4f"
            _perfil_label = "RURAL / SIERRA"
            _perfil_desc  = f"Sánchez ganó +{_tramo_sanchez:.2f} pts vs RLA +{_tramo_rla:.2f} en el último tramo — perfil andino/rural predominante."
        elif _tramo_rla > _tramo_sanchez + 1:
            _perfil_color = "#1a2e4a"
            _perfil_label = "URBANO / LIMA"
            _perfil_desc  = f"RLA ganó +{_tramo_rla:.2f} pts vs Sánchez +{_tramo_sanchez:.2f} en el último tramo — perfil urbano/Lima predominante."
        else:
            _perfil_color = "#6c584c"
            _perfil_label = "MIXTO"
            _perfil_desc  = f"Tramo equilibrado: RLA +{_tramo_rla:.2f}, Sánchez +{_tramo_sanchez:.2f} — actas de origen mixto."

        st.markdown(
            f'<div style="background:{_perfil_color};color:#fff;border-radius:6px;'
            f'padding:10px 16px;margin:10px 0 6px 0;">'
            f'<b>Perfil del último tramo: {_perfil_label}</b><br>'
            f'<span style="font-size:0.93em">{_perfil_desc}</span></div>',
            unsafe_allow_html=True,
        )

        # Proyección: lineal + Opción D
        _ui_gap_series  = [s["gap"] for s in _snapshots_ui]
        _ui_acta_series = [s["actas"] for s in _snapshots_ui]
        _ui_gap_deltas  = [_ui_gap_series[i] - _ui_gap_series[i-1] for i in range(1, len(_ui_gap_series))]
        _ui_avg_delta   = sum(_ui_gap_deltas) / len(_ui_gap_deltas)
        _ui_remaining   = 100.0 - _ui_acta_series[-1]
        _ui_step_size   = max(abs(_ui_acta_series[-1] - _ui_acta_series[-2]), 0.01)
        _ui_steps_left  = _ui_remaining / _ui_step_size
        _ui_last        = _snapshots_ui[-1]

        _ui_proj_lineal_gap = round(_ui_gap_series[-1] + _ui_avg_delta * _ui_steps_left, 2)
        _ui_proj_lineal_rla = _ui_last["rla"]
        _ui_proj_lineal_san = _ui_last["sanchez"]

        _ui_actas_cont  = _ui_acta_series[-1] / 100
        _ui_actas_pend  = 1 - _ui_actas_cont
        _ui_proj_d_rla  = round(_ui_last["rla"]     * _ui_actas_cont + ANCLA["rla"]     * _ui_actas_pend, 2)
        _ui_proj_d_san  = round(_ui_last["sanchez"] * _ui_actas_cont + ANCLA["sanchez"] * _ui_actas_pend, 2)
        _ui_proj_d_gap  = round(_ui_proj_d_rla - _ui_proj_d_san, 2)

        _col_lineal = "#BF0D3E" if _ui_proj_lineal_gap < 1.5 else "#1a2e4a"
        _col_d      = "#BF0D3E" if _ui_proj_d_gap      < 1.5 else "#00a86b"

        st.markdown(f"""
<div style="background:#fff;border:1px solid #e0e6f0;
            border-radius:8px;padding:16px 20px;margin:10px 0;">
  <div style="font-family:DM Mono,monospace;font-size:0.72rem;
              color:#6b7a99;text-transform:uppercase;
              letter-spacing:0.06em;margin-bottom:12px;">
    Proyección gap final RLA — Sánchez
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;">
    <div>
      <div style="font-size:0.75rem;color:#6b7a99;margin-bottom:4px;">
        Extrapolación lineal pura
      </div>
      <div style="font-size:1.4rem;font-weight:700;color:{_col_lineal};">
        {_ui_proj_lineal_gap:+.2f} pts
      </div>
      <div style="font-size:0.75rem;color:#6b7a99;">
        RLA {_ui_proj_lineal_rla:.2f}% vs Sánchez {_ui_proj_lineal_san:.2f}%
      </div>
    </div>
    <div style="border-left:2px solid #e0e6f0;padding-left:16px;">
      <div style="font-size:0.75rem;color:#6b7a99;margin-bottom:4px;">
        Proyección con ancla Datum×0.6 + Ipsos×0.4
      </div>
      <div style="font-size:1.4rem;font-weight:700;color:{_col_d};">
        {_ui_proj_d_gap:+.2f} pts
      </div>
      <div style="font-size:0.75rem;color:#6b7a99;">
        RLA {_ui_proj_d_rla:.2f}% vs Sánchez {_ui_proj_d_san:.2f}%
      </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
        # ── Anomaly detection v2 ──────────────────────────────────────────────
        with st.expander("Monitor de Consistencia Estadística"):
            import numpy as _np
            import json as _json_anom

            ALERTS_FILE = "data/context/anomaly_alerts.json"
            _RURAL_REGIONS  = ["Cajamarca", "Apurímac", "Huancavelica", "Ayacucho",
                                "Puno", "Huánuco", "Cusco", "Amazonas"]
            _URBAN_REGIONS  = ["Lima", "Callao"]
            _WINDOW         = 5     # rolling window for median/MAD baseline
            _MAD_SCALE      = 1.4826  # makes MAD consistent with std for normal distributions

            # ── 1. Validate snapshots ──────────────────────────────────────────
            _valid_snaps = []
            for _s in _snapshots_ui:
                if _s.get("_fallback"):
                    continue
                if _valid_snaps:
                    if _s["actas"] <= _valid_snaps[-1]["actas"]:
                        continue  # regression or duplicate
                _valid_snaps.append(_s)

            if len(_valid_snaps) < 4:
                st.info(f"Se necesitan al menos 4 snapshots válidos para análisis robusto "
                        f"({len(_valid_snaps)} disponibles).")
            else:
                # ── 2. Build interval table ────────────────────────────────────
                _intervals = []
                for _i in range(1, len(_valid_snaps)):
                    _prev = _valid_snaps[_i - 1]
                    _curr = _valid_snaps[_i]
                    _actas_d = round(_curr["actas"] - _prev["actas"], 3)
                    if _actas_d <= 0:
                        continue
                    for _cand, _key in [("RLA", "rla"), ("Sánchez", "sanchez")]:
                        _cand_d = round(_curr[_key] - _prev[_key], 4)
                        _intervals.append({
                            "idx":        _i,
                            "label":      f"{_prev['hora']} → {_curr['hora']}",
                            "actas_start": _prev["actas"],
                            "actas_end":   _curr["actas"],
                            "actas_delta": _actas_d,
                            "candidate":   _cand,
                            "cand_delta":  _cand_d,
                            "rate":        round(abs(_cand_d) / _actas_d, 5),
                            "snap_start":  _prev,
                            "snap_end":    _curr,
                        })

                # ── 3. Classification helpers ─────────────────────────────────
                #
                # _classify_context() → one of four labels:
                #   "Explicado por composición"       — direction+magnitude fit territorial
                #   "Compatible con composición"      — direction fits, magnitude still unusual
                #   "No atribuido con datos actuales" — change doesn't fit available context
                #   "Datos insuficientes"             — missing regional data
                #
                # _magnitude_band() → "Baja" | "Media" | "Alta" | "Extrema"
                #
                # _decision_matrix()  → (accion, level) from matrix spec

                def _classify_context(cand, cand_delta, observed_rate, median_rate,
                                      mad_scaled, regional_df, window_rates):
                    # Option B fix: Condition C uses residual vs territorial_expected,
                    # not raw mad_score. This makes "Explicado" reachable when the
                    # observed rate is close to what territorial composition predicts,
                    # even if the baseline MAD score is high.
                    try:
                        if regional_df is None or regional_df.empty:
                            return "Datos insuficientes"
                        col = "López Aliaga" if cand == "RLA" else "Sánchez" if cand == "Sánchez" else None
                        if col is None or col not in regional_df.columns:
                            return "Datos insuficientes"
                        col_mean = regional_df[col].mean()
                        if col_mean == 0:
                            return "Datos insuficientes"

                        # Condition A — direction consistent with dominant territorial zone
                        if cand == "RLA":
                            zone_avg    = regional_df[regional_df["Region"].isin(_URBAN_REGIONS)][col].mean()
                            ratio       = zone_avg / col_mean
                            zone_strong = ratio > 1.3
                            direction_ok = True  # RLA both rising (urban) and falling (rural) are territorial
                        else:  # Sánchez
                            zone_avg    = regional_df[regional_df["Region"].isin(_RURAL_REGIONS)][col].mean()
                            ratio       = zone_avg / col_mean
                            zone_strong = ratio > 1.5
                            direction_ok = cand_delta > 0  # Sánchez rising = rural batch

                        # Condition B — candidate historically overperforms in that zone
                        hist_overperforms = zone_strong  # zone ratio encodes historical strength

                        # Condition C (Option B fix, best-fit scale) — residual vs territorial_expected
                        # We do NOT know which batch type arrived in each interval. Instead of
                        # guessing via cand_delta direction (unreliable: Sánchez can go +0.02 in
                        # a coastal batch), we compute BOTH urban and rural territorial_expected
                        # and take the one that minimizes the residual (best compositional fit).
                        # ctx_mad_ok = True when the best-fit residual is < 1 MAD unit — meaning
                        # the observed rate is well-explained by at least one territorial scenario.
                        if cand == "RLA":
                            rural_avg  = regional_df[~regional_df["Region"].isin(_URBAN_REGIONS)][col].mean()
                            rural_exp  = median_rate * (rural_avg  / col_mean) if col_mean > 0 else median_rate
                            urban_exp  = median_rate * (zone_avg   / col_mean) if col_mean > 0 else median_rate
                        else:  # Sánchez
                            urban_avg  = regional_df[~regional_df["Region"].isin(_RURAL_REGIONS)][col].mean()
                            rural_exp  = median_rate * (zone_avg   / col_mean) if col_mean > 0 else median_rate
                            urban_exp  = median_rate * (urban_avg  / col_mean) if col_mean > 0 else median_rate
                        # Pick the scenario closest to observed (best compositional fit)
                        _use_rural    = abs(observed_rate - rural_exp) <= abs(observed_rate - urban_exp)
                        terr_expected = rural_exp if _use_rural else urban_exp
                        _best_scenario = "rural" if _use_rural else "urban"
                        residual      = observed_rate - terr_expected
                        residual_mad  = abs(residual) / mad_scaled if mad_scaled > 1e-6 else float("inf")
                        ctx_mad_ok    = residual_mad < 1.0

                        conditions_met = sum([zone_strong, hist_overperforms and direction_ok, ctx_mad_ok])

                        if zone_strong and direction_ok and ctx_mad_ok:
                            _label = "Explicado por composición"
                        elif conditions_met >= 2 or (zone_strong and direction_ok):
                            _label = "Compatible con composición"
                        else:
                            _label = "No atribuido con datos actuales"
                        # Return label + residual diagnostics for table display
                        return (_label, round(terr_expected, 5), round(residual, 5),
                                round(residual_mad, 2), _best_scenario)
                    except Exception:
                        return ("Datos insuficientes", 0.0, 0.0, 0.0, "—")

                def _magnitude_band(mad_score):
                    if mad_score < 3.0:
                        return "Baja"
                    elif mad_score < 4.5:
                        return "Media"
                    elif mad_score < 6.0:
                        return "Alta"
                    else:
                        return "Extrema"

                # Decision matrix: (clasif_key, band) → (accion, level)
                # Hard rule: "Datos insuficientes" never → Rojo
                _MATRIX = {
                    # Baja (2–3)
                    ("Explicado por composición",       "Baja"):   ("Monitorear",          "🟡 Amarillo"),
                    ("Compatible con composición",      "Baja"):   ("Monitorear",          "🟡 Amarillo"),
                    ("No atribuido con datos actuales", "Baja"):   ("Revisión manual",     "🟡 Amarillo"),
                    ("Datos insuficientes",             "Baja"):   ("Monitorear",          "🟡 Amarillo"),
                    # Media (3–4.5)
                    ("Explicado por composición",       "Media"):  ("Monitorear",          "🟡 Amarillo"),
                    ("Compatible con composición",      "Media"):  ("Revisión manual",     "🟡 Amarillo"),
                    ("No atribuido con datos actuales", "Media"):  ("Revisión prioritaria","🔴 Rojo"),
                    ("Datos insuficientes",             "Media"):  ("Revisión manual",     "🟡 Amarillo"),
                    # Alta (4.5–6)
                    ("Explicado por composición",       "Alta"):   ("Revisión manual",     "🟡 Amarillo"),
                    ("Compatible con composición",      "Alta"):   ("Revisión prioritaria","🔴 Rojo"),
                    ("No atribuido con datos actuales", "Alta"):   ("Revisión prioritaria","🔴 Rojo"),
                    ("Datos insuficientes",             "Alta"):   ("Revisión manual",     "🟡 Amarillo"),
                    # Extrema (>6)
                    ("Explicado por composición",       "Extrema"):("Revisión manual",     "🟡 Amarillo"),
                    ("Compatible con composición",      "Extrema"):("Revisión prioritaria","🔴 Rojo"),
                    ("No atribuido con datos actuales", "Extrema"):("Revisión prioritaria","🔴 Rojo"),
                    ("Datos insuficientes",             "Extrema"):("Revisión manual",     "🟡 Amarillo"),
                }

                def _decision(clasif, band):
                    return _MATRIX.get((clasif, band), ("Revisión manual", "🟡 Amarillo"))

                # ── 4. Flag anomalies with rolling median + MAD ────────────────
                _alerts          = []
                _n_yellow        = 0
                _n_red           = 0
                _n_explicado     = 0
                _n_compatible    = 0
                _n_no_atribuido  = 0
                _n_insuficiente  = 0
                _n_prioritaria   = 0

                for _j, _iv in enumerate(_intervals):
                    _prior_rates = [
                        x["rate"] for x in _intervals[:_j]
                        if x["candidate"] == _iv["candidate"]
                    ]
                    if len(_prior_rates) < 3:
                        continue  # need at least 3 prior points for robust baseline
                    _window_rates = _prior_rates[-_WINDOW:]
                    _median     = float(_np.median(_window_rates))
                    _mad        = float(_np.median(_np.abs(_np.array(_window_rates) - _median)))
                    _mad_scaled = _mad * _MAD_SCALE
                    if _mad_scaled < 1e-6:
                        continue  # all prior intervals identical — skip
                    _mad_score = round(abs(_iv["rate"] - _median) / _mad_scaled, 2)

                    if _mad_score < 2.0:
                        continue

                    (_clasif, _terr_exp, _residual,
                     _residual_mad, _best_scenario) = _classify_context(
                        _iv["candidate"], _iv["cand_delta"],
                        _iv["rate"], _median, _mad_scaled,
                        _pm_regional if not _pm_regional.empty else None,
                        _window_rates,
                    )
                    _band           = _magnitude_band(_mad_score)
                    _accion, _level = _decision(_clasif, _band)
                    _desv_pct       = round((_iv["rate"] - _median) / _median * 100, 1) if _median > 0 else 0.0

                    _alert = {
                        "interval":       _iv["label"],
                        "actas_start":    _iv["actas_start"],
                        "actas_end":      _iv["actas_end"],
                        "candidate":      _iv["candidate"],
                        "expected_rate":  round(_median, 5),
                        "terr_expected":  _terr_exp,
                        "observed_rate":  _iv["rate"],
                        "residual":       _residual,
                        "residual_norm":  _residual_mad,
                        "desv_pct":       _desv_pct,
                        "MAD_score":      _mad_score,
                        "band":           _band,
                        "best_scenario":  _best_scenario,
                        "clasificacion":  _clasif,
                        "accion":         _accion,
                        "alert_level":    _level,
                        "_snap_start":    _iv["snap_start"],
                        "_snap_end":      _iv["snap_end"],
                    }
                    _alerts.append(_alert)

                    if _level == "🔴 Rojo":
                        _n_red += 1
                    else:
                        _n_yellow += 1
                    if _clasif == "Explicado por composición":
                        _n_explicado += 1
                    elif _clasif == "Compatible con composición":
                        _n_compatible += 1
                    elif _clasif == "No atribuido con datos actuales":
                        _n_no_atribuido += 1
                    else:
                        _n_insuficiente += 1
                    if _accion == "Revisión prioritaria":
                        _n_prioritaria += 1

                # ── 5. Summary header ──────────────────────────────────────────
                _n_total   = len(_intervals) // 2  # pairs per interval
                _hdr_color = "#c75146" if _n_red > 0 else ("#f0a500" if _n_yellow > 0 else "#2d6a4f")
                st.markdown(
                    f'<div style="display:flex;flex-wrap:wrap;gap:20px;padding:10px 0 6px 0;">'
                    f'<span style="font-size:0.82rem;color:#6b7a99;">Intervalos analizados: <b>{_n_total}</b></span>'
                    f'<span style="font-size:0.82rem;color:#f0a500;">🟡 Amarillo: <b>{_n_yellow}</b></span>'
                    f'<span style="font-size:0.82rem;color:#c75146;">🔴 Rojo: <b>{_n_red}</b></span>'
                    f'<span style="font-size:0.82rem;color:#2d6a4f;">Explicados: <b>{_n_explicado}</b></span>'
                    f'<span style="font-size:0.82rem;color:#1a6e8e;">Compatibles: <b>{_n_compatible}</b></span>'
                    f'<span style="font-size:0.82rem;color:{_hdr_color};">No atribuidos: <b>{_n_no_atribuido}</b></span>'
                    f'<span style="font-size:0.82rem;color:#6b7a99;">Datos insuficientes: <b>{_n_insuficiente}</b></span>'
                    f'<span style="font-size:0.82rem;color:#c75146;">Revisión prioritaria: <b>{_n_prioritaria}</b></span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # ── 6. Alert table or clean signal ─────────────────────────────
                if not _alerts:
                    st.markdown(
                        '<div style="color:#2d6a4f;font-weight:600;padding:6px 0;">'
                        '✓ Sin anomalías detectadas</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    _solo_criticos = st.checkbox(
                        "Mostrar solo casos críticos",
                        value=False,
                        help=(
                            "Nivel 🔴 Rojo · Clasificación 'Compatible con composición' · "
                            "Residuo norm. > 3.0 — los únicos casos que requieren revisión humana real."
                        ),
                    )
                    _alerts_display = [
                        a for a in _alerts
                        if (
                            a["alert_level"] == "🔴 Rojo"
                            and a["clasificacion"] == "Compatible con composición"
                            and a["residual_norm"] > 3.0
                        )
                    ] if _solo_criticos else _alerts

                    if _solo_criticos and not _alerts_display:
                        st.markdown(
                            '<div style="color:#2d6a4f;font-weight:600;padding:6px 0;">'
                            '✓ Sin casos críticos activos</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        _display_cols = ["interval", "actas_start", "actas_end", "candidate",
                                         "terr_expected", "observed_rate", "residual", "residual_norm",
                                         "desv_pct", "MAD_score", "band", "clasificacion",
                                         "accion", "alert_level"]
                        _anom_df = pd.DataFrame([{k: a[k] for k in _display_cols} for a in _alerts_display])
                        _anom_df.columns = ["Intervalo", "Actas inicio", "Actas fin", "Candidato",
                                            "Esp. territorial", "Observado", "Residuo", "Residuo norm.",
                                            "Desviación %", "MAD score", "Banda",
                                            "Clasificación contextual", "Acción", "Nivel"]
                        _anom_df["Desviación %"] = _anom_df["Desviación %"].apply(
                            lambda x: f"{x:+.1f}%"
                        )
                        _anom_df["Residuo"] = _anom_df["Residuo"].apply(lambda x: f"{x:+.5f}")
                        _anom_df["Residuo norm."] = _anom_df["Residuo norm."].apply(lambda x: f"{x:.2f}")
                        _highlight = {
                            i: "#c75146" if row["Nivel"] == "🔴 Rojo" else "#f0a500"
                            for i, row in _anom_df.iterrows()
                        }
                        st.markdown(styled_table(_anom_df, highlight_rows=_highlight),
                                    unsafe_allow_html=True)
                        st.markdown(
                            '<div style="font-size:0.75rem;color:#6b7a99;padding:4px 0 8px 0;">'
                            '🟡 <b>Amarillo</b>: MAD 2–3 (cualquier clasif.) · MAD &gt;3 si Explicado o Datos insuficientes'
                            ' &nbsp;·&nbsp; '
                            '🔴 <b>Rojo</b>: MAD &gt;3 + Compatible, o MAD &gt;4.5 + No atribuido'
                            ' &nbsp;·&nbsp; '
                            '"Datos insuficientes" se mantiene en amarillo independientemente del MAD'
                            '</div>',
                            unsafe_allow_html=True,
                        )

                    # ── 7. Persist alerts to disk ──────────────────────────────
                    try:
                        _existing = []
                        if os.path.exists(ALERTS_FILE):
                            with open(ALERTS_FILE, "r") as _f:
                                _existing = _json_anom.load(_f)
                        _existing_keys = {
                            (a["interval"], a["candidate"]) for a in _existing
                        }
                        _new_alerts = [
                            {k: v for k, v in a.items() if not k.startswith("_")}
                            for a in _alerts
                            if (a["interval"], a["candidate"]) not in _existing_keys
                        ]
                        if _new_alerts:
                            os.makedirs(os.path.dirname(ALERTS_FILE), exist_ok=True)
                            with open(ALERTS_FILE, "w") as _f:
                                _json_anom.dump(_existing + _new_alerts, _f,
                                                ensure_ascii=False, indent=2)
                    except Exception as _e:
                        st.caption(f"No se pudo persistir alertas: {_e}")

                st.caption(
                    "Desviación estadística no implica fraude — "
                    "solo activa revisión adicional."
                )
    else:
        st.info("Se necesitan al menos 2 snapshots para mostrar la evolución de la brecha. "
                "Los snapshots se guardan automáticamente cada vez que las actas avanzan ≥0.5%.")

    # ── Anomaly monitor summary for context injection ────────────────────────
    _ALERTS_FILE_CTX = "data/context/anomaly_alerts.json"
    _anomaly_context = ""
    try:
        if os.path.exists(_ALERTS_FILE_CTX):
            with open(_ALERTS_FILE_CTX, "r") as _fa:
                _ctx_alerts = json.load(_fa)
            if _ctx_alerts:
                # Schema-tolerant helpers: v3 uses "clasificacion"/"accion"/"band";
                # v2 used "composition_label" with no "accion"/"band".
                def _ctx_clasif(a):
                    return a.get("clasificacion") or a.get("composition_label", "")
                def _ctx_accion(a):
                    return a.get("accion", "")
                def _ctx_band(a):
                    return a.get("band", "—")

                _ctx_n_total  = len(_ctx_alerts)
                _ctx_n_yellow = sum(1 for a in _ctx_alerts if "Amarillo" in a.get("alert_level", ""))
                _ctx_n_red    = sum(1 for a in _ctx_alerts if "Rojo"     in a.get("alert_level", ""))
                _ctx_n_exp    = sum(1 for a in _ctx_alerts if _ctx_clasif(a) == "Explicado por composición")
                _ctx_n_comp   = sum(1 for a in _ctx_alerts if _ctx_clasif(a) == "Compatible con composición")
                _ctx_n_noatr  = sum(1 for a in _ctx_alerts if _ctx_clasif(a) == "No atribuido con datos actuales")
                _ctx_n_insuf  = sum(1 for a in _ctx_alerts if _ctx_clasif(a) == "Datos insuficientes")
                _ctx_n_prio   = sum(1 for a in _ctx_alerts if _ctx_accion(a) == "Revisión prioritaria")
                _ctx_top      = max(_ctx_alerts, key=lambda a: a.get("MAD_score", 0))
                _ctx_conclusion = (
                    "Cero intervalos clasificados como No atribuido. "
                    "Todas las anomalías son compatibles con cambio de composición territorial."
                    if _ctx_n_noatr == 0
                    else f"{_ctx_n_noatr} intervalos sin atribución contextual — requieren revisión."
                )
                _anomaly_context = (
                    f"\n=== MONITOR DE CONSISTENCIA ESTADÍSTICA ===\n"
                    f"Intervalos analizados: {_ctx_n_total} · "
                    f"🟡 Amarillo: {_ctx_n_yellow} · 🔴 Rojo: {_ctx_n_red}\n"
                    f"Explicados: {_ctx_n_exp} · Compatibles: {_ctx_n_comp} · "
                    f"No atribuidos: {_ctx_n_noatr} · Datos insuficientes: {_ctx_n_insuf}\n"
                    f"Revisión prioritaria: {_ctx_n_prio}\n"
                    f"Intervalo más significativo: {_ctx_top.get('interval', '—')} "
                    f"({_ctx_top.get('candidate', '—')}) — "
                    f"MAD {_ctx_top.get('MAD_score', '—')} · "
                    f"Banda {_ctx_band(_ctx_top)} · "
                    f"{_ctx_clasif(_ctx_top)} · "
                    f"Acción: {_ctx_accion(_ctx_top) or '—'}\n"
                    f"Conclusión: {_ctx_conclusion}\n"
                )
    except Exception:
        _anomaly_context = ""

    # ── Chat panel ────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Consultas sobre los datos")
    st.caption("Pregunta sobre resultados ONPE, mapa regional o cualquier análisis de primera vuelta.")

    _system_context = f"""
Eres un analista electoral senior especializado en Peru 2026.
Responde SOLO en español. Sé directo y basa todo en datos.

DATOS DISPONIBLES:

ONPE oficial al {_pm_pct_actas:.1f}% actas:
{_top6_onpe}

Datum CR 100%: Keiko 16.8%, López Aliaga 12.9%, Nieto 11.6%,
Belmont 10.1%, Sánchez 9.4%

Mapa regional: Keiko lidera {_keiko_regions} regiones,
Sánchez {_sanchez_regions}, López Aliaga {_aliaga_regions}

Urbano/rural: Sánchez 7.9% urbano vs 33.8% rural.
López Aliaga: 13.1% urbano vs 3.0% rural.

Voto extranjero: López Aliaga 26.9%, Sánchez 2.0%

Segunda vuelta 7 junio: Keiko vs López Aliaga confirmado.
Antivoto Keiko: 54% (IEP febrero 2026).

{_math_block}

NOTA METODOLÓGICA: No disponemos de datos de actas
pendientes desagregadas por región vía API. Por tanto,
no es posible calcular una probabilidad estadísticamente
robusta de que Sánchez alcance a López Aliaga.
Si te preguntan por probabilidades, explica la brecha
en votos y el contexto regional, pero NO des un porcentaje
de probabilidad — sería metodológicamente indefendible.
{gap_context}{_anomaly_context}"""

    if "chat_postmortem" not in st.session_state:
        st.session_state["chat_postmortem"] = []

    for _msg in st.session_state["chat_postmortem"]:
        with st.chat_message(_msg["role"]):
            st.markdown(_msg["content"])

    if _prompt_input := st.chat_input("Pregunta sobre los datos..."):
        st.session_state["chat_postmortem"].append(
            {"role": "user", "content": _prompt_input}
        )
        with st.chat_message("user"):
            st.markdown(_prompt_input)

        with st.chat_message("assistant"):
            from openai import OpenAI as _OAI_pm
            _pm_client = _OAI_pm(api_key=os.environ.get("OPENAI_API_KEY"))
            _pm_messages = [{"role": "system", "content": _system_context}]
            _pm_messages += st.session_state["chat_postmortem"]
            _pm_response = _pm_client.chat.completions.create(
                model="gpt-4o",
                max_tokens=600,
                messages=_pm_messages,
            )
            _pm_reply = _pm_response.choices[0].message.content
            st.markdown(_pm_reply)
            st.session_state["chat_postmortem"].append(
                {"role": "assistant", "content": _pm_reply}
            )

    st.button(
        "Limpiar conversación",
        on_click=lambda: st.session_state.update({"chat_postmortem": []}),
    )

# ── Tab Análisis de Anomalías ─────────────────────────────────────────────────
with t_anomalias:
    import numpy as _np_an
    import io as _io

    st.subheader("📊 Análisis de Anomalías — RLA vs Sánchez")
    st.caption("Datos ONPE en tiempo real · Histórico de 36 snapshots · Detección estadística de tramos inusuales")

    # ── Shared live data ──────────────────────────────────────────────────────
    _an_raw        = cached_fetch_onpe_data()
    _an_totales    = parse_totales(_an_raw.get("totales", {}))
    _an_candidates = parse_candidates(_an_raw.get("participantes", {}))

    _an_pct        = _an_totales.get("pct_contabilizadas", 0.0)
    _an_conta      = _an_totales.get("actas_contabilizadas", 0)
    _an_total_ac   = _an_totales.get("actas_total", 0)
    _an_pendientes = _an_total_ac - _an_conta
    _an_jee_count  = _an_totales.get("enviadas_jee", 0)
    _an_jee_pct    = _an_totales.get("actas_enviadas_jee_pct", 0.0)
    _an_pend_jee   = _an_totales.get("pendientesJee", 0)
    if not _an_pend_jee:
        _an_pend_jee = _an_totales.get("enviadas_jee", 0)  # fallback

    _an_raw_ts = _an_totales.get("ultima_actualizacion", "")
    try:
        _an_ultima = datetime.fromtimestamp(int(str(_an_raw_ts)[:10])).strftime("%d/%m/%Y %H:%M")
    except Exception:
        _an_ultima = str(_an_raw_ts)

    _an_rla_data = next((c for c in _an_candidates if "LÓPEZ ALIAGA" in c.get("name", "") or "LOPEZ ALIAGA" in c.get("name", "")), {})
    _an_san_data = next((c for c in _an_candidates if "SANCHEZ" in c.get("name", "")), {})
    _an_rla_votos = _an_rla_data.get("votos", 0)
    _an_san_votos = _an_san_data.get("votos", 0)
    _an_rla_pct   = _an_rla_data.get("pct_validos", 0.0)
    _an_san_pct   = _an_san_data.get("pct_validos", 0.0)
    _an_gap_votes = _an_san_votos - _an_rla_votos   # positive = Sánchez ahead
    _an_total_vv  = _an_totales.get("total_votos_validos", 0)

    # ── Snapshots ─────────────────────────────────────────────────────────────
    _an_snaps_raw = []
    if os.path.exists(SNAPSHOTS_FILE):
        with open(SNAPSHOTS_FILE, "r") as _f:
            _an_snaps_raw = json.load(_f)

    # Filter: valid actas > 0, monotonically increasing actas
    _an_snaps = []
    for _s in _an_snaps_raw:
        if _s.get("actas", 0) <= 0:
            continue
        if _an_snaps and _s["actas"] <= _an_snaps[-1]["actas"]:
            continue
        _an_snaps.append(_s)

    # ═════════════════════════════════════════════════════════════════════════
    # SECCIÓN 1 — Estado actual en tiempo real
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### Sección 1 — Estado actual en tiempo real")

    _s1c1, _s1c2, _s1c3, _s1c4 = st.columns(4)
    with _s1c1:
        metric_card("Actas contabilizadas", f"{_an_pct:.3f}%", "#1a2e4a")
    with _s1c2:
        metric_card("Contabilizadas / Total", f"{_an_conta:,} / {_an_total_ac:,}", "#1a2e4a")
    with _s1c3:
        metric_card("Actas pendientes", f"{_an_pendientes:,}", "#f0a500" if _an_pendientes > 0 else "#2d6a4f")
    with _s1c4:
        _jee_color = "#c75146" if _an_jee_pct > 3.0 else "#f0a500"
        metric_card("Actas enviadas JEE", f"{_an_jee_count:,} ({_an_jee_pct:.2f}%)", _jee_color)

    if _an_jee_pct > 3.0:
        st.error(
            f"⚠️ Alerta: {_an_jee_pct:.2f}% de actas están en el JEE ({_an_jee_count:,} actas). "
            f"Supera el umbral del 3% — estas actas están fuera del conteo regular y requieren resolución del JNE."
        )
    elif _an_jee_pct > 0:
        st.warning(
            f"🔶 {_an_jee_count:,} actas en el JEE ({_an_jee_pct:.2f}%) — pendiente resolución JNE."
        )

    st.progress(min(_an_pct / 100, 1.0), text=f"{_an_pct:.3f}% · Última actualización ONPE: {_an_ultima}")

    _s1ra, _s1rb = st.columns(2)
    with _s1ra:
        _gap_sign = "+" if _an_gap_votes > 0 else ""
        _gap_color = "#c75146" if _an_gap_votes > 0 else "#1a6e8e"
        st.markdown(
            f'<div style="background:#fff;border:1px solid #e0e6f0;border-left:4px solid {_gap_color};'
            f'border-radius:8px;padding:14px 18px;">'
            f'<div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#6b7a99;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:6px;">Brecha en votos (Sánchez − RLA)</div>'
            f'<div style="font-size:1.6rem;font-weight:700;color:{_gap_color};">{_gap_sign}{_an_gap_votes:,}</div>'
            f'<div style="font-size:0.8rem;color:#6b7a99;margin-top:4px;">RLA {_an_rla_pct:.4f}% · Sánchez {_an_san_pct:.4f}%</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with _s1rb:
        st.markdown(
            f'<div style="background:#fff;border:1px solid #e0e6f0;border-left:4px solid #6b7a99;'
            f'border-radius:8px;padding:14px 18px;">'
            f'<div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#6b7a99;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:6px;">Votos válidos totales procesados</div>'
            f'<div style="font-size:1.6rem;font-weight:700;color:#1a2e4a;">{_an_total_vv:,}</div>'
            f'<div style="font-size:0.8rem;color:#6b7a99;margin-top:4px;">~{_an_total_vv//_an_conta if _an_conta else 0:,} votos/acta promedio</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ═════════════════════════════════════════════════════════════════════════
    # SECCIÓN 2 — Evolución del gap
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### Sección 2 — Evolución del gap RLA vs Sánchez")
    st.caption("Gap = Sánchez% − RLA% · Positivo = Sánchez adelante · Negativo = RLA adelante")

    if len(_an_snaps) >= 2:
        _snap_df = pd.DataFrame(_an_snaps)
        # gap in snapshots is rla - sanchez; we want sanchez - rla for the chart
        _snap_df["gap_chart"] = _snap_df["sanchez"] - _snap_df["rla"]
        _snap_df["label"]     = _snap_df.apply(
            lambda r: f"{r['hora']} ({r['actas']:.1f}%)", axis=1
        )

        # Find top-3 intervals with biggest single gap change
        _gap_vals   = _snap_df["gap_chart"].tolist()
        _actas_vals = _snap_df["actas"].tolist()
        _deltas = [
            {"idx": i, "delta": abs(_gap_vals[i] - _gap_vals[i - 1]),
             "signed": _gap_vals[i] - _gap_vals[i - 1],
             "actas": _actas_vals[i]}
            for i in range(1, len(_gap_vals))
        ]
        _top_deltas = sorted(_deltas, key=lambda x: x["delta"], reverse=True)[:3]
        _annot_actas = {d["actas"] for d in _top_deltas}

        fig_gap = go.Figure()

        # Zero reference line
        fig_gap.add_hline(y=0, line_dash="dot", line_color="#6b7a99",
                          annotation_text="Empate", annotation_position="right")

        # Gap line
        fig_gap.add_trace(go.Scatter(
            x=_snap_df["actas"],
            y=_snap_df["gap_chart"],
            mode="lines+markers",
            name="Gap (Sánchez − RLA)",
            line=dict(color="#1a2e4a", width=2.5),
            marker=dict(
                size=[10 if a in _annot_actas else 5 for a in _snap_df["actas"]],
                color=["#c75146" if a in _annot_actas else "#1a2e4a" for a in _snap_df["actas"]],
            ),
            hovertemplate="Actas: %{x:.2f}%<br>Gap: %{y:+.4f} pp<extra></extra>",
        ))

        # Annotate top-3 variation points
        for _d in _top_deltas:
            _row = _snap_df[_snap_df["actas"] == _d["actas"]].iloc[0]
            _sign = "+" if _d["signed"] > 0 else ""
            fig_gap.add_annotation(
                x=_row["actas"], y=_row["gap_chart"],
                text=f"{_row['hora']}<br>{_sign}{_d['signed']:.3f}pp",
                showarrow=True, arrowhead=2, arrowcolor="#c75146",
                font=dict(size=10, color="#c75146"),
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="#c75146", borderwidth=1,
                ay=-40,
            )

        fig_gap.update_layout(
            height=380,
            margin=dict(l=40, r=40, t=20, b=40),
            paper_bgcolor="#f8f9fb",
            plot_bgcolor="#ffffff",
            xaxis=dict(
                title="% Actas contabilizadas",
                tickformat=".1f",
                ticksuffix="%",
                gridcolor="#e0e6f0",
                linecolor="#e0e6f0",
            ),
            yaxis=dict(
                title="Gap en puntos porcentuales",
                tickformat="+.3f",
                gridcolor="#e0e6f0",
                zeroline=True, zerolinecolor="#6b7a99", zerolinewidth=1.5,
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            font=dict(family="DM Sans, sans-serif", color="#1a2e4a"),
        )
        st.plotly_chart(fig_gap, use_container_width=True)

        # Table of top variations
        _top_df = pd.DataFrame([
            {
                "Momento":      _snap_df[_snap_df["actas"] == d["actas"]].iloc[0]["hora"],
                "Actas %":      f"{d['actas']:.2f}%",
                "Δ Gap (pp)":   f"{d['signed']:+.4f}",
                "Magnitud":     f"{d['delta']:.4f}",
            }
            for d in _top_deltas
        ])
        st.caption("Tres momentos de mayor variación del gap:")
        st.markdown(styled_table(_top_df), unsafe_allow_html=True)
    else:
        st.info("Se necesitan al menos 2 snapshots válidos para el gráfico.")

    # ═════════════════════════════════════════════════════════════════════════
    # SECCIÓN 3 — Detección de anomalías estadísticas
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### Sección 3 — Detección de anomalías estadísticas")
    st.caption("Velocidad del gap = cambio en pp por punto porcentual de actas procesadas")

    if len(_an_snaps) >= 4:
        # Build intervals: velocity of gap change
        _vel_rows = []
        for _i in range(1, len(_an_snaps)):
            _prev_s = _an_snaps[_i - 1]
            _curr_s = _an_snaps[_i]
            _da = _curr_s["actas"] - _prev_s["actas"]
            if _da <= 0:
                continue
            _dg = (_curr_s["sanchez"] - _curr_s["rla"]) - (_prev_s["sanchez"] - _prev_s["rla"])
            _vel = _dg / _da
            _vel_rows.append({
                "Intervalo":      f"{_prev_s['hora']} → {_curr_s['hora']}",
                "Actas inicio":   _prev_s["actas"],
                "Actas fin":      _curr_s["actas"],
                "Δ Actas":        round(_da, 3),
                "Δ Gap (pp)":     round(_dg, 4),
                "Velocidad":      round(_vel, 5),
                "RLA inicio":     _prev_s["rla"],
                "RLA fin":        _curr_s["rla"],
                "Sánchez inicio": _prev_s["sanchez"],
                "Sánchez fin":    _curr_s["sanchez"],
            })

        _vels = _np_an.array([r["Velocidad"] for r in _vel_rows])
        _vel_mean = float(_np_an.mean(_vels))
        _vel_std  = float(_np_an.std(_vels))
        _threshold = 2.0 * _vel_std

        for _r in _vel_rows:
            _zscore = abs(_r["Velocidad"] - _vel_mean) / _vel_std if _vel_std > 1e-9 else 0
            _r["Z-score"]  = round(_zscore, 2)
            _r["Anomalía"] = "🔴 Sí" if _zscore > 2.0 else "✅ No"

        _anom_rows   = [r for r in _vel_rows if r["Anomalía"] == "🔴 Sí"]
        _normal_rows = [r for r in _vel_rows if r["Anomalía"] == "✅ No"]

        # Summary bar
        st.markdown(
            f'<div style="display:flex;gap:24px;padding:8px 0;">'
            f'<span style="font-size:0.83rem;color:#6b7a99;">Intervalos: <b>{len(_vel_rows)}</b></span>'
            f'<span style="font-size:0.83rem;color:#2d6a4f;">✅ Normales: <b>{len(_normal_rows)}</b></span>'
            f'<span style="font-size:0.83rem;color:#c75146;">🔴 Anomalías (>2σ): <b>{len(_anom_rows)}</b></span>'
            f'<span style="font-size:0.83rem;color:#6b7a99;">Velocidad media: <b>{_vel_mean:+.5f}</b> · σ: <b>{_vel_std:.5f}</b></span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Velocity chart
        _vel_fig = go.Figure()
        _vel_fig.add_hline(y=_vel_mean, line_dash="dash", line_color="#6b7a99",
                           annotation_text=f"Media {_vel_mean:+.5f}", annotation_position="right")
        _vel_fig.add_hrect(y0=_vel_mean - _threshold, y1=_vel_mean + _threshold,
                           fillcolor="rgba(0,168,107,0.08)", line_width=0,
                           annotation_text="Banda ±2σ", annotation_position="top left")
        _vel_x  = [r["Actas fin"] for r in _vel_rows]
        _vel_y  = [r["Velocidad"] for r in _vel_rows]
        _vel_colors = ["#c75146" if r["Anomalía"] == "🔴 Sí" else "#1a2e4a" for r in _vel_rows]
        _vel_fig.add_trace(go.Bar(
            x=_vel_x, y=_vel_y,
            marker_color=_vel_colors,
            name="Velocidad gap",
            hovertemplate="Actas: %{x:.2f}%<br>Velocidad: %{y:+.5f}<extra></extra>",
        ))
        _vel_fig.update_layout(
            height=280,
            margin=dict(l=40, r=40, t=10, b=40),
            paper_bgcolor="#f8f9fb", plot_bgcolor="#ffffff",
            xaxis=dict(title="% Actas al final del tramo", ticksuffix="%", gridcolor="#e0e6f0"),
            yaxis=dict(title="Velocidad del gap (pp/pp)", gridcolor="#e0e6f0",
                       zeroline=True, zerolinecolor="#6b7a99"),
            font=dict(family="DM Sans, sans-serif", color="#1a2e4a"),
        )
        st.plotly_chart(_vel_fig, use_container_width=True)

        # Anomaly table
        if _anom_rows:
            st.markdown("#### Tramos anómalos (|Z| > 2σ)")
            _display_cols = ["Intervalo", "Actas inicio", "Actas fin", "Δ Actas",
                             "Δ Gap (pp)", "Velocidad", "Z-score", "Anomalía"]
            _anom_display_df = pd.DataFrame([{k: r[k] for k in _display_cols} for r in _anom_rows])
            _highlight_anom = {i: "#c75146" for i in range(len(_anom_rows))}
            st.markdown(styled_table(_anom_display_df, highlight_rows=_highlight_anom),
                        unsafe_allow_html=True)
        else:
            st.success("✅ No se detectaron tramos con variación superior a 2 desviaciones estándar.")

        # CSV download of full velocity table
        _all_csv_df = pd.DataFrame([
            {k: r[k] for k in ["Intervalo", "Actas inicio", "Actas fin",
                                "Δ Actas", "Δ Gap (pp)", "Velocidad", "Z-score", "Anomalía"]}
            for r in _vel_rows
        ])
        st.download_button(
            label="⬇ Exportar tabla completa CSV",
            data=_all_csv_df.to_csv(index=False, encoding="utf-8-sig"),
            file_name="anomalias_gap_rla_sanchez.csv",
            mime="text/csv",
        )
        st.caption(
            "Anomalía estadística no implica fraude — puede reflejar ingreso de lotes de actas "
            "de territorios con perfil electoral diferente al promedio nacional."
        )
    else:
        st.info("Se necesitan al menos 4 snapshots para el análisis estadístico.")

    # ═════════════════════════════════════════════════════════════════════════
    # SECCIÓN 4 — Proyección final
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### Sección 4 — Proyección final")

    _votos_por_acta  = (_an_total_vv / _an_conta) if _an_conta > 0 else 182.0
    _votos_restantes = _votos_por_acta * _an_pendientes
    _votos_jee_520   = _votos_por_acta * 520  # fixed 520 pending JEE actas

    def _pct_needed(gap_v, pool_v):
        """% RLA must capture in a 2-candidate split to close gap_v votes from pool_v."""
        if pool_v <= 0:
            return 100.0
        return min((pool_v + gap_v + 1) / 2 / pool_v * 100, 100.0)

    _pct_all  = _pct_needed(_an_gap_votes, _votos_restantes)
    _pct_jee  = _pct_needed(_an_gap_votes, _votos_jee_520)

    def _semaforo(pct):
        if pct < 52.0:
            return "🟢", "#2d6a4f", "Probable", "La ventaja requerida está dentro de márgenes históricos normales para RLA."
        elif pct < 58.0:
            return "🟡", "#b07800", "Posible pero difícil", "Requiere que RLA domine claramente los votos restantes — posible si son actas urbanas/diáspora."
        else:
            return "🔴", "#c75146", "Matemáticamente muy difícil", "El porcentaje requerido excede ampliamente el desempeño actual de RLA y la tendencia favorable a Sánchez."

    _sem_all, _col_all, _lbl_all, _desc_all  = _semaforo(_pct_all)
    _sem_jee, _col_jee, _lbl_jee, _desc_jee  = _semaforo(_pct_jee)

    _s4c1, _s4c2 = st.columns(2)
    with _s4c1:
        st.markdown(
            f'<div style="background:#fff;border:2px solid {_col_all};border-radius:10px;padding:18px 22px;">'
            f'<div style="font-size:2.5rem;margin-bottom:4px;">{_sem_all}</div>'
            f'<div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#6b7a99;text-transform:uppercase;letter-spacing:0.06em;">Todas las actas restantes ({_an_pendientes:,})</div>'
            f'<div style="font-size:1.5rem;font-weight:700;color:{_col_all};margin:4px 0;">{_lbl_all}</div>'
            f'<div style="font-size:1.1rem;font-weight:600;color:#1a2e4a;">RLA necesita <b>{_pct_all:.1f}%</b> de {_votos_restantes:,.0f} votos estimados</div>'
            f'<div style="font-size:0.82rem;color:#6b7a99;margin-top:6px;">{_desc_all}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with _s4c2:
        st.markdown(
            f'<div style="background:#fff;border:2px solid {_col_jee};border-radius:10px;padding:18px 22px;">'
            f'<div style="font-size:2.5rem;margin-bottom:4px;">{_sem_jee}</div>'
            f'<div style="font-family:DM Mono,monospace;font-size:0.72rem;color:#6b7a99;text-transform:uppercase;letter-spacing:0.06em;">Solo actas pendientes JEE (520)</div>'
            f'<div style="font-size:1.5rem;font-weight:700;color:{_col_jee};margin:4px 0;">{_lbl_jee}</div>'
            f'<div style="font-size:1.1rem;font-weight:600;color:#1a2e4a;">RLA necesita <b>{_pct_jee:.1f}%</b> de {_votos_jee_520:,.0f} votos estimados</div>'
            f'<div style="font-size:0.82rem;color:#6b7a99;margin-top:6px;">{_desc_jee}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div style="background:#f8f9fb;border:1px solid #e0e6f0;border-radius:8px;'
        f'padding:14px 18px;margin-top:12px;font-size:0.85rem;">'
        f'<b>Contexto de tendencia:</b> En los 36 snapshots históricos, RLA bajó de '
        f'<b>12.906%</b> → <b>{_an_rla_pct:.3f}%</b> mientras Sánchez subió de '
        f'<b>9.841%</b> → <b>{_an_san_pct:.3f}%</b>. La tendencia estructural favorece a Sánchez. '
        f'Brecha actual: Sánchez lleva <b>{_an_gap_votes:,} votos</b> de ventaja ({_an_san_pct - _an_rla_pct:+.4f} pp).'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ═════════════════════════════════════════════════════════════════════════
    # SECCIÓN 5 — Contexto regional
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### Sección 5 — Contexto regional")

    _an_regional = regional_live if not regional_live.empty else fetch_all_regional()

    if not _an_regional.empty and "López Aliaga" in _an_regional.columns and "Sánchez" in _an_regional.columns:
        _lima_row = _an_regional[_an_regional["Region"] == "Lima"]
        _cusco_row = _an_regional[_an_regional["Region"] == "Cusco"]

        _s5c1, _s5c2 = st.columns(2)
        with _s5c1:
            st.markdown("#### Lima")
            if not _lima_row.empty:
                _lr = _lima_row.iloc[0]
                _rla_lima  = _lr.get("López Aliaga", 0)
                _san_lima  = _lr.get("Sánchez", 0)
                _ldr_lima  = _lr.get("Lider", "—")
                _ldr_pct_l = _lr.get("Lider %", 0)
                _diff_lima = _rla_lima - _san_lima
                st.markdown(
                    f'<div style="background:#fff;border:1px solid #e0e6f0;border-left:4px solid #1a2e4a;border-radius:8px;padding:14px 18px;">'
                    f'<b>Líder: {_ldr_lima}</b> ({_ldr_pct_l:.1f}%)<br>'
                    f'RLA: <b>{_rla_lima:.2f}%</b> · Sánchez: <b>{_san_lima:.2f}%</b><br>'
                    f'Diferencia RLA−Sánchez: <b style="color:{"#1a6e8e" if _diff_lima > 0 else "#c75146"}">{_diff_lima:+.2f} pp</b>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Lima no disponible en datos regionales.")

        with _s5c2:
            st.markdown("#### Cusco")
            if not _cusco_row.empty:
                _cr = _cusco_row.iloc[0]
                _rla_cusco  = _cr.get("López Aliaga", 0)
                _san_cusco  = _cr.get("Sánchez", 0)
                _ldr_cusco  = _cr.get("Lider", "—")
                _ldr_pct_c  = _cr.get("Lider %", 0)
                _diff_cusco = _rla_cusco - _san_cusco
                st.markdown(
                    f'<div style="background:#fff;border:1px solid #e0e6f0;border-left:4px solid #2d6a4f;border-radius:8px;padding:14px 18px;">'
                    f'<b>Líder: {_ldr_cusco}</b> ({_ldr_pct_c:.1f}%)<br>'
                    f'RLA: <b>{_rla_cusco:.2f}%</b> · Sánchez: <b>{_san_cusco:.2f}%</b><br>'
                    f'Diferencia RLA−Sánchez: <b style="color:{"#1a6e8e" if _diff_cusco > 0 else "#c75146"}">{_diff_cusco:+.2f} pp</b>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Cusco no disponible en datos regionales.")

        # Bar chart: RLA vs Sánchez by region
        _reg_bar = _an_regional[["Region", "López Aliaga", "Sánchez"]].copy()
        _reg_bar = _reg_bar.sort_values("Sánchez", ascending=False).head(15)
        _fig_bar = go.Figure()
        _fig_bar.add_trace(go.Bar(
            name="RLA", x=_reg_bar["Region"], y=_reg_bar["López Aliaga"],
            marker_color="#1a2e4a",
        ))
        _fig_bar.add_trace(go.Bar(
            name="Sánchez", x=_reg_bar["Region"], y=_reg_bar["Sánchez"],
            marker_color="#c75146",
        ))
        _fig_bar.update_layout(
            barmode="group", height=320,
            margin=dict(l=20, r=20, t=20, b=80),
            paper_bgcolor="#f8f9fb", plot_bgcolor="#ffffff",
            xaxis=dict(tickangle=-35, gridcolor="#e0e6f0"),
            yaxis=dict(title="% votos válidos", ticksuffix="%", gridcolor="#e0e6f0"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            font=dict(family="DM Sans, sans-serif", color="#1a2e4a"),
        )
        st.caption("Top 15 regiones por % Sánchez — RLA vs Sánchez")
        st.plotly_chart(_fig_bar, use_container_width=True)

    st.info(
        "**Exterior:** No disponible via API pública de la ONPE. "
        "El endpoint por ubigeo no incluye circunscripción exterior en el catálogo público. "
        "Dato conocido de conteos rápidos: RLA 26.9% en diáspora vs 2.0% Sánchez."
    )
    st.warning(
        f"**Actas JEE:** {_an_jee_count:,} actas enviadas al JEE ({_an_jee_pct:.2f}%) "
        f"no tienen breakdown regional disponible via API pública. "
        f"Su distribución territorial es desconocida — factor de incertidumbre clave para la proyección final."
    )

    # ═════════════════════════════════════════════════════════════════════════
    # EXPORTAR COMO PDF (HTML imprimible)
    # ═════════════════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown("### Exportar análisis")

    _snap_table_html = ""
    if len(_an_snaps) >= 2 and "_vel_rows" in dir():
        _snap_table_html = pd.DataFrame(_an_snaps)[
            ["hora", "actas", "rla", "sanchez", "gap"]
        ].rename(columns={
            "hora": "Hora", "actas": "Actas %",
            "rla": "RLA %", "sanchez": "Sánchez %", "gap": "Gap (RLA−Sán)"
        }).to_html(index=False, border=0)

    _anom_table_html = ""
    if "_anom_rows" in dir() and _anom_rows:
        _anom_table_html = pd.DataFrame([
            {k: r[k] for k in ["Intervalo", "Actas inicio", "Actas fin",
                                "Δ Gap (pp)", "Velocidad", "Z-score"]}
            for r in _anom_rows
        ]).to_html(index=False, border=0)
    else:
        _anom_table_html = "<p>Sin anomalías detectadas (|Z| > 2σ).</p>"

    _html_report = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Análisis de Anomalías — RLA vs Sánchez · Peru 2026</title>
<style>
  body {{ font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; color: #1a2e4a; font-size: 14px; }}
  h1 {{ color: #1a2e4a; border-bottom: 3px solid #BF0D3E; padding-bottom: 8px; }}
  h2 {{ color: #1a2e4a; margin-top: 32px; border-left: 4px solid #1a2e4a; padding-left: 10px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }}
  th {{ background: #1a2e4a; color: #fff; padding: 7px 10px; text-align: left; }}
  td {{ padding: 6px 10px; border-bottom: 1px solid #e0e6f0; }}
  tr:nth-child(even) td {{ background: #f8f9fb; }}
  .semaforo {{ display: inline-block; padding: 6px 14px; border-radius: 6px; font-weight: 700; margin: 4px 0; }}
  .red {{ background: #fde8e8; color: #c75146; }}
  .yellow {{ background: #fff8e6; color: #b07800; }}
  .green {{ background: #e6f7ef; color: #2d6a4f; }}
  .note {{ background: #f8f9fb; border-left: 4px solid #6b7a99; padding: 10px 14px; margin: 12px 0; font-size: 13px; color: #6b7a99; }}
  @media print {{ body {{ margin: 20px; }} }}
</style>
</head>
<body>
<h1>Análisis de Anomalías — RLA vs Sánchez</h1>
<p><b>Generado:</b> {datetime.now().strftime("%d/%m/%Y %H:%M")} · <b>Datos ONPE al:</b> {_an_pct:.3f}% de actas</p>

<h2>1. Estado actual</h2>
<table>
<tr><th>Métrica</th><th>Valor</th></tr>
<tr><td>Actas contabilizadas</td><td><b>{_an_pct:.3f}%</b> ({_an_conta:,} / {_an_total_ac:,})</td></tr>
<tr><td>Actas pendientes</td><td><b>{_an_pendientes:,}</b></td></tr>
<tr><td>Actas enviadas JEE</td><td><b>{_an_jee_count:,} ({_an_jee_pct:.2f}%)</b></td></tr>
<tr><td>RLA votos / %</td><td>{_an_rla_votos:,} · {_an_rla_pct:.4f}%</td></tr>
<tr><td>Sánchez votos / %</td><td>{_an_san_votos:,} · {_an_san_pct:.4f}%</td></tr>
<tr><td>Brecha (Sánchez − RLA)</td><td><b>{_an_gap_votes:,} votos · {_an_san_pct - _an_rla_pct:+.4f} pp</b></td></tr>
<tr><td>Última actualización ONPE</td><td>{_an_ultima}</td></tr>
</table>
{"<p style='color:#c75146;font-weight:700;'>⚠️ ALERTA: JEE supera el 3% del total de actas.</p>" if _an_jee_pct > 3.0 else ""}

<h2>2. Histórico de snapshots</h2>
{_snap_table_html if _snap_table_html else "<p>No disponible.</p>"}

<h2>3. Tramos anómalos (|Z| > 2σ)</h2>
{_anom_table_html}

<h2>4. Proyección final</h2>
<p><b>Todas las actas restantes ({_an_pendientes:,}):</b>
<span class="semaforo {"red" if _pct_all >= 58 else "yellow" if _pct_all >= 52 else "green"}">{_sem_all} {_lbl_all} — RLA necesita {_pct_all:.1f}%</span></p>
<p><b>Solo actas pendientes JEE (520):</b>
<span class="semaforo {"red" if _pct_jee >= 58 else "yellow" if _pct_jee >= 52 else "green"}">{_sem_jee} {_lbl_jee} — RLA necesita {_pct_jee:.1f}%</span></p>

<h2>5. Contexto regional</h2>
<p>Datos de votos por región disponibles via API por ubigeo. <b>Exterior y JEE</b> no tienen breakdown regional via API pública.</p>
<p>Dato de conteos rápidos (Transparencia/Ipsos): RLA 26.9% diáspora vs Sánchez 2.0%.</p>
<div class="note">Las {_an_jee_count:,} actas del JEE ({_an_jee_pct:.2f}%) no tienen distribución territorial disponible — factor de incertidumbre clave.</div>

<p style="margin-top:40px;font-size:11px;color:#6b7a99;">Fuente: ONPE oficial · resultadoelectoral.onpe.gob.pe · Generado por Electoral Intelligence Engine</p>
</body>
</html>"""

    st.download_button(
        label="📄 Exportar análisis completo (HTML/PDF)",
        data=_html_report.encode("utf-8"),
        file_name=f"anomalias_rla_sanchez_{datetime.now().strftime('%Y%m%d_%H%M')}.html",
        mime="text/html",
        help="Abre el archivo en tu navegador y usa Imprimir → Guardar como PDF",
    )
    st.caption("El archivo HTML se puede imprimir como PDF desde cualquier navegador (Ctrl+P → Guardar como PDF).")

# ── Tab Fuentes ────────────────────────────────────────────────────────────────
with t5:
    from src.normalizer import load_polls
    polls = load_polls(DATA_PATH)
    _badge_color = {"simulacro": "blue", "intencion_voto": "green", "voto_valido": "orange"}
    QUALITY_LABELS = {
        "official_pdf":          "Fuente oficial PDF",
        "official_web":          "Fuente oficial web",
        "secondary_media":       "Fuente secundaria / prensa",
        "manual_reconstruction": "Reconstrucción manual",
    }
    for p in polls:
        quality = p.get("source_quality", "secondary_media")
        qlabel = QUALITY_LABELS.get(quality, "Fuente secundaria / prensa")
        expander_title = f"{p['pollster']} — {p['publication_date']} · {qlabel}"
        with st.expander(expander_title):
            st.caption(f"source_quality: {quality}")
            color = _badge_color.get(p["poll_type"], "gray")
            st.markdown(f"**Tipo de medición:** :{color}[{p['poll_type']}]")
            url = p.get("source_url") or ""
            url_cell = f"[{url}]({url})" if url else "—"
            notes = p.get("notes", "—")
            st.markdown(f"""
| Campo | Valor |
|---|---|
| Trabajo de campo | {p['fieldwork_start']} → {p['fieldwork_end']} |
| Muestra | {p['sample_size']} · Margen error ±{p['margin_of_error']}% |
| Indecisos | {p['undecided_pct']}% · Blanco/Nulo {p['blank_null_pct']}% |
| URL fuente | {url_cell} |
| Notas | {notes} |
""")
    st.info(
        "Proyección anclada · Datos ONPE oficiales. "
        "Basado en encuestas disponibles al 6 abril 2026. No predice resultado oficial. "
        "La incertidumbre real es mayor que cualquier número aquí mostrado."
    )
