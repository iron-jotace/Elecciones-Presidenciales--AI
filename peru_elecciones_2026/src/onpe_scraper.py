import requests
import json
import os
import sys
import time
import pandas as pd
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ONPE_MAX_RETRIES, ONPE_BACKOFF_SECONDS
try:
    from src.onpe_schema import (
        FIELD_CANDIDATE_NAME, FIELD_CANDIDATE_PARTY,
        FIELD_CANDIDATE_VOTES, FIELD_CANDIDATE_PCT_VALID, FIELD_CANDIDATE_PCT_ISSUED,
        FIELD_TOTALES_PCT_ACTAS, FIELD_TOTALES_COUNT,
        FIELD_TOTALES_TOTAL, FIELD_TOTALES_UPDATED_AT,
        FIELD_TOTALES_VOTOS_EMITIDOS, FIELD_TOTALES_VOTOS_VALIDOS,
        FIELD_TOTALES_ENVIADAS_JEE, FIELD_TOTALES_PCT_ENVIADAS_JEE,
        MIN_CANDIDATES,
    )
except ImportError:
    from onpe_schema import (
        FIELD_CANDIDATE_NAME, FIELD_CANDIDATE_PARTY,
        FIELD_CANDIDATE_VOTES, FIELD_CANDIDATE_PCT_VALID, FIELD_CANDIDATE_PCT_ISSUED,
        FIELD_TOTALES_PCT_ACTAS, FIELD_TOTALES_COUNT,
        FIELD_TOTALES_TOTAL, FIELD_TOTALES_UPDATED_AT,
        FIELD_TOTALES_VOTOS_EMITIDOS, FIELD_TOTALES_VOTOS_VALIDOS,
        FIELD_TOTALES_ENVIADAS_JEE, FIELD_TOTALES_PCT_ENVIADAS_JEE,
        MIN_CANDIDATES,
    )

ONPE_LAST_VALID_FILE = "data/onpe/last_valid_snapshot.json"

MAX_RETRIES = ONPE_MAX_RETRIES
BACKOFF = ONPE_BACKOFF_SECONDS

ENDPOINTS = {
    "participantes": "https://resultadoelectoral.onpe.gob.pe/presentacion-backend/eleccion-presidencial/participantes-ubicacion-geografica-nombre?idEleccion=10&tipoFiltro=eleccion",
    "totales": "https://resultadoelectoral.onpe.gob.pe/presentacion-backend/resumen-general/totales?idEleccion=10&tipoFiltro=eleccion",
    "mesas": "https://resultadoelectoral.onpe.gob.pe/presentacion-backend/mesa/totales?tipoFiltro=eleccion",
    "departamentos": "https://resultadoelectoral.onpe.gob.pe/presentacion-backend/ubigeos/departamentos?idEleccion=10&idAmbitoGeografico=1",
    "participantes_regional": "https://resultadoelectoral.onpe.gob.pe/presentacion-backend/eleccion-presidencial/participantes-ubicacion-geografica-nombre?tipoFiltro=ambito_geografico&idAmbitoGeografico=1&listRegiones=TODOS,PER%C3%9A,EXTRANJERO&idEleccion=10",
}

HEADERS = {
    "authority": "resultadoelectoral.onpe.gob.pe",
    "method": "GET",
    "scheme": "https",
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate, br, zstd",
    "Accept-Language": "en-GB,en-US;q=0.9,en;q=0.8",
    "Content-Type": "application/json",
    "Referer": "https://resultadoelectoral.onpe.gob.pe/main/presidenciales",
    "Sec-Ch-Ua": '"Chromium";v="146", "Not-A-Brand";v="24", "Google Chrome";v="146"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"macOS"',
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-origin",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36"
}

def save_last_valid(data: dict):
    os.makedirs(os.path.dirname(ONPE_LAST_VALID_FILE), exist_ok=True)
    with open(ONPE_LAST_VALID_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load_last_valid() -> dict:
    if os.path.exists(ONPE_LAST_VALID_FILE):
        with open(ONPE_LAST_VALID_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            data["_fallback"] = True
            return data
    return {}


def _validate_onpe_response(data: dict) -> bool:
    """Validate minimum structure of ONPE API response."""
    try:
        if not isinstance(data, dict):
            return False

        # Validate participantes structure
        participantes = data.get("participantes", {})
        if not isinstance(participantes, dict):
            return False
        part_data = participantes.get("data", None)
        if not isinstance(part_data, list) or len(part_data) < MIN_CANDIDATES:
            return False

        # Validate at least 3 real candidates have required fields
        # (some rows may be blank-vote entries without pct fields — skip those)
        valid_candidates = 0
        for c in part_data:
            if not isinstance(c, dict):
                continue
            if FIELD_CANDIDATE_NAME in c and FIELD_CANDIDATE_PCT_VALID in c:
                valid_candidates += 1
            if valid_candidates >= 3:
                break
        if valid_candidates < 3:
            return False

        # Validate totales structure
        totales = data.get("totales", {})
        if not isinstance(totales, dict):
            return False
        tot_data = totales.get("data", None)
        if not isinstance(tot_data, dict):
            return False
        if FIELD_TOTALES_PCT_ACTAS not in tot_data:
            return False

        # Validate actas % is a reasonable number
        pct = tot_data.get(FIELD_TOTALES_PCT_ACTAS, -1)
        if not isinstance(pct, (int, float)) or pct < 0 or pct > 100:
            return False

        return True

    except Exception as e:
        print(f"ONPE validation error: {e}")
        return False


def _fetch_onpe_raw() -> dict:
    results = {}
    for name, url in ENDPOINTS.items():
        try:
            r = requests.get(url, headers=HEADERS, timeout=10)
            r.raise_for_status()
            results[name] = r.json()
        except Exception as e:
            results[name] = {"error": str(e)}
    return results


def fetch_onpe_data() -> dict:
    for attempt, wait in enumerate(BACKOFF):
        try:
            data = _fetch_onpe_raw()
            if _validate_onpe_response(data):
                save_last_valid(data)
                return data
            else:
                raise ValueError("Incomplete response")
        except Exception as e:
            print(f"ONPE fetch attempt {attempt + 1} failed: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(wait)

    print("WARNING: Using last valid ONPE snapshot")
    return load_last_valid()

def save_snapshot(data: dict):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"data/onpe/snapshot_{timestamp}.json"
    import os
    os.makedirs("data/onpe", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"timestamp": timestamp, "data": data}, f,
                  ensure_ascii=False, indent=2)
    print(f"Snapshot guardado: {path}")
    return path

def parse_candidates(data: dict) -> list:
    candidates = data.get("data", [])
    return [
        {
            "name":         c.get(FIELD_CANDIDATE_NAME, ""),
            "party":        c.get(FIELD_CANDIDATE_PARTY, ""),
            "votos":        c.get(FIELD_CANDIDATE_VOTES, 0),
            "pct_validos":  c.get(FIELD_CANDIDATE_PCT_VALID, 0.0),
            "pct_emitidos": c.get(FIELD_CANDIDATE_PCT_ISSUED, 0.0),
        }
        for c in candidates
    ]

def parse_totales(data: dict) -> dict:
    t = data.get("data", {})
    return {
        "pct_contabilizadas":    t.get(FIELD_TOTALES_PCT_ACTAS, 0.0),
        "actas_contabilizadas":  t.get(FIELD_TOTALES_COUNT, 0),
        "actas_total":           t.get(FIELD_TOTALES_TOTAL, 0),
        "ultima_actualizacion":  t.get(FIELD_TOTALES_UPDATED_AT, ""),
        "total_votos_emitidos":  t.get(FIELD_TOTALES_VOTOS_EMITIDOS, 0),
        "total_votos_validos":   t.get(FIELD_TOTALES_VOTOS_VALIDOS, 0),
        "enviadas_jee":          t.get(FIELD_TOTALES_ENVIADAS_JEE, 0),
        "actas_enviadas_jee_pct": t.get(FIELD_TOTALES_PCT_ENVIADAS_JEE, 0.0),
    }

def get_top_candidates(data: dict) -> list:
    return parse_candidates(data)[:10]

def build_regional_projection(data: dict) -> "pd.DataFrame":
    """Regional breakdown not available via public API."""
    import pandas as pd
    return pd.DataFrame()

DEPARTAMENTOS_UBIGEO = {
    "Amazonas":     "010000",
    "Áncash":       "020000",
    "Apurímac":     "030000",
    "Arequipa":     "040000",
    "Ayacucho":     "050000",
    "Cajamarca":    "060000",
    "Callao":       "240000",
    "Cusco":        "070000",
    "Huancavelica": "080000",
    "Huánuco":      "090000",
    "Ica":          "100000",
    "Junín":        "110000",
    "La Libertad":  "120000",
    "Lambayeque":   "130000",
    "Lima":         "140000",
    "Loreto":       "150000",
    "Madre de Dios":"160000",
    "Moquegua":     "170000",
    "Pasco":        "180000",
    "Piura":        "190000",
    "Puno":         "210000",
    "San Martín":   "220000",
    "Tacna":        "230000",
    "Tumbes":       "250000",
    "Ucayali":      "260000",
}

# GeoJSON NOMBDEP values (uppercase, no accents) for choropleth matching
_REGION_TO_GEOJSON = {
    "Amazonas":     "AMAZONAS",
    "Áncash":       "ANCASH",
    "Apurímac":     "APURIMAC",
    "Arequipa":     "AREQUIPA",
    "Ayacucho":     "AYACUCHO",
    "Cajamarca":    "CAJAMARCA",
    "Callao":       "CALLAO",
    "Cusco":        "CUSCO",
    "Huancavelica": "HUANCAVELICA",
    "Huánuco":      "HUANUCO",
    "Ica":          "ICA",
    "Junín":        "JUNIN",
    "La Libertad":  "LA LIBERTAD",
    "Lambayeque":   "LAMBAYEQUE",
    "Lima":         "LIMA",
    "Loreto":       "LORETO",
    "Madre de Dios":"MADRE DE DIOS",
    "Moquegua":     "MOQUEGUA",
    "Pasco":        "PASCO",
    "Piura":        "PIURA",
    "Puno":         "PUNO",
    "San Martín":   "SAN MARTIN",
    "Tacna":        "TACNA",
    "Tumbes":       "TUMBES",
    "Ucayali":      "UCAYALI",
}

TOP_CANDIDATES = [
    "KEIKO SOFIA FUJIMORI HIGUCHI",
    "RAFAEL BERNARDO LÓPEZ ALIAGA CAZORLA",
    "JORGE NIETO MONTESINOS",
    "RICARDO PABLO BELMONT CASSINELLI",
    "ROBERTO HELBERT SANCHEZ PALOMINO",
    "PABLO ALFONSO LOPEZ CHAU NAVA",
]

CANDIDATE_SHORT = {
    "KEIKO SOFIA FUJIMORI HIGUCHI":         "Keiko Fujimori",
    "RAFAEL BERNARDO LÓPEZ ALIAGA CAZORLA": "Rafael López Aliaga",
    "JORGE NIETO MONTESINOS":               "Jorge Nieto",
    "RICARDO PABLO BELMONT CASSINELLI":     "Ricardo Belmont",
    "ROBERTO HELBERT SANCHEZ PALOMINO":     "Roberto Sánchez",
    "PABLO ALFONSO LOPEZ CHAU NAVA":        "Alfonso López-Chau",
}


def fetch_regional_results(ubigeo: str) -> list:
    """Fetch candidate results for a specific department by ubigeo code."""
    url = (
        f"https://resultadoelectoral.onpe.gob.pe/presentacion-backend/"
        f"eleccion-presidencial/participantes-ubicacion-geografica-nombre"
        f"?tipoFiltro=ubigeo_nivel_01"
        f"&idAmbitoGeografico=1"
        f"&ubigeoNivel1={ubigeo}"
        f"&listRegiones=TODOS,PER%C3%9A,EXTRANJERO"
        f"&idEleccion=10"
    )
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        return r.json().get("data", [])
    except Exception as e:
        print(f"fetch_regional_results({ubigeo}) ERROR: {e}")
        return []


def fetch_all_regional() -> pd.DataFrame:
    """
    Fetch top candidates for all 25 departments.
    Returns DataFrame with columns:
    Region, Departamento, Lider, Lider %, Keiko, López Aliaga,
    Nieto, Belmont, Sánchez, López-Chau
    """
    rows = []
    failed = []
    for region, ubigeo in DEPARTAMENTOS_UBIGEO.items():
        candidates = fetch_regional_results(ubigeo)
        if not candidates:
            failed.append(f"{region} ({ubigeo})")
            continue

        sorted_c = sorted(candidates,
                          key=lambda x: x.get("porcentajeVotosValidos", 0),
                          reverse=True)
        leader = sorted_c[0] if sorted_c else {}

        def get_pct(name):
            for c in candidates:
                if c.get("nombreCandidato", "") == name:
                    return round(c.get("porcentajeVotosValidos", 0), 2)
            return 0.0

        rows.append({
            "Region":        region,
            "Departamento":  _REGION_TO_GEOJSON.get(region, region.upper()),
            "Lider":         CANDIDATE_SHORT.get(
                                 leader.get("nombreCandidato", ""),
                                 leader.get("nombreCandidato", "")
                             ),
            "Lider %":       round(leader.get("porcentajeVotosValidos", 0), 1),
            "Keiko":         get_pct("KEIKO SOFIA FUJIMORI HIGUCHI"),
            "López Aliaga":  get_pct("RAFAEL BERNARDO LÓPEZ ALIAGA CAZORLA"),
            "Nieto":         get_pct("JORGE NIETO MONTESINOS"),
            "Belmont":       get_pct("RICARDO PABLO BELMONT CASSINELLI"),
            "Sánchez":       get_pct("ROBERTO HELBERT SANCHEZ PALOMINO"),
            "López-Chau":    get_pct("PABLO ALFONSO LOPEZ CHAU NAVA"),
        })

    if failed:
        print(f"FAILED DEPARTMENTS ({len(failed)}): {failed}")
    print(f"SUCCESS: {len(rows)} departments loaded")
    return pd.DataFrame(rows).sort_values("Keiko", ascending=False)


def fetch_regional_with_actas() -> pd.DataFrame:
    """
    Fetch candidate scores + vote-based completion proxy for all 25 departments.

    Per-department actas % is NOT exposed by the ONPE public API.
    The /resumen-general/totales endpoint ignores ubigeo parameters and always
    returns the national aggregate. The /mesa/totales endpoint returns 204 for
    ubigeo filters. No other endpoint provides this breakdown.

    This function derives a completion proxy from vote counts:
        dept_vote_share = dept_total_valid_votes / national_total_valid_votes * 100
    This is NOT the same as actas %, but correlates with it at national completion levels.

    URL structure (working):
        GET /presentacion-backend/eleccion-presidencial/participantes-ubicacion-geografica-nombre
            ?tipoFiltro=ubigeo_nivel_01
            &idAmbitoGeografico=1
            &ubigeoNivel1={6-digit-ubigeo}
            &listRegiones=TODOS,PER%C3%9A,EXTRANJERO
            &idEleccion=10

    Returns DataFrame with columns:
        Region, Departamento, total_votos, vote_share_pct,
        Lider, Lider %, Keiko, López Aliaga, Nieto, Belmont, Sánchez, López-Chau
    """
    # Fetch national total valid votes for share computation
    try:
        r = requests.get(
            "https://resultadoelectoral.onpe.gob.pe/presentacion-backend/"
            "resumen-general/totales?idEleccion=10&tipoFiltro=eleccion",
            headers=HEADERS, timeout=10
        )
        national_data = r.json().get("data", {})
        national_valid_votes = national_data.get("totalVotosValidos", 0)
    except Exception as e:
        print(f"fetch_regional_with_actas: could not get national totals: {e}")
        national_valid_votes = 0

    rows = []
    failed = []
    for region, ubigeo in DEPARTAMENTOS_UBIGEO.items():
        candidates = fetch_regional_results(ubigeo)
        if not candidates:
            failed.append(f"{region} ({ubigeo})")
            continue

        dept_valid_votes = sum(c.get("totalVotosValidos", 0) for c in candidates)
        vote_share_pct = (
            round(dept_valid_votes / national_valid_votes * 100, 2)
            if national_valid_votes > 0 else None
        )

        sorted_c = sorted(
            candidates,
            key=lambda x: x.get("porcentajeVotosValidos", 0),
            reverse=True,
        )
        leader = sorted_c[0] if sorted_c else {}

        def get_pct(name, _cands=candidates):
            for c in _cands:
                if c.get("nombreCandidato", "") == name:
                    return round(c.get("porcentajeVotosValidos", 0), 2)
            return 0.0

        rows.append({
            "Region":         region,
            "Departamento":   _REGION_TO_GEOJSON.get(region, region.upper()),
            "total_votos":    dept_valid_votes,
            "vote_share_pct": vote_share_pct,
            "Lider":          CANDIDATE_SHORT.get(
                                  leader.get("nombreCandidato", ""),
                                  leader.get("nombreCandidato", ""),
                              ),
            "Lider %":        round(leader.get("porcentajeVotosValidos", 0), 1),
            "Keiko":          get_pct("KEIKO SOFIA FUJIMORI HIGUCHI"),
            "López Aliaga":   get_pct("RAFAEL BERNARDO LÓPEZ ALIAGA CAZORLA"),
            "Nieto":          get_pct("JORGE NIETO MONTESINOS"),
            "Belmont":        get_pct("RICARDO PABLO BELMONT CASSINELLI"),
            "Sánchez":        get_pct("ROBERTO HELBERT SANCHEZ PALOMINO"),
            "López-Chau":     get_pct("PABLO ALFONSO LOPEZ CHAU NAVA"),
        })

    if failed:
        print(f"fetch_regional_with_actas FAILED ({len(failed)}): {failed}")
    print(f"fetch_regional_with_actas SUCCESS: {len(rows)} departments")
    return pd.DataFrame(rows).sort_values("vote_share_pct", ascending=False)


if __name__ == "__main__":
    for nombre, ubigeo in DEPARTAMENTOS_UBIGEO.items():
        candidates = fetch_regional_results(ubigeo)
        top3 = sorted(candidates,
                      key=lambda x: x.get("porcentajeVotosValidos", 0),
                      reverse=True)[:3]
        print(f"\n{nombre} ({ubigeo}):")
        print(f"  Total candidatos: {len(candidates)}")
        for c in top3:
            print(f"  - {c.get('nombreCandidato','?')}: "
                  f"{c.get('porcentajeVotosValidos','?')}% válidos | "
                  f"actas: {c.get('porcentajeActasContabilizadas','?')}%")
