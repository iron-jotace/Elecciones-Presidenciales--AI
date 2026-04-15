# config.py — Supuestos explícitos del modelo
# Cambiar aquí afecta toda la app automáticamente

# === ANCLA DE CONTEOS RÁPIDOS ===
# Ponderación Datum vs Ipsos/Transparencia
# Datum al 100% pesa más por cobertura completa
ANCLA_DATUM_WEIGHT = 0.6
ANCLA_IPSOS_WEIGHT = 0.4

ANCLA_RESULTS = {
    "keiko":   16.8 * ANCLA_DATUM_WEIGHT + 17.1 * ANCLA_IPSOS_WEIGHT,
    "rla":     12.9 * ANCLA_DATUM_WEIGHT + 11.3 * ANCLA_IPSOS_WEIGHT,
    "sanchez":  9.4 * ANCLA_DATUM_WEIGHT + 12.4 * ANCLA_IPSOS_WEIGHT,
    "nieto":   11.6 * ANCLA_DATUM_WEIGHT + 10.7 * ANCLA_IPSOS_WEIGHT,
    "belmont": 10.1 * ANCLA_DATUM_WEIGHT + 10.2 * ANCLA_IPSOS_WEIGHT,
}

# === SNAPSHOTS ONPE ===
# Mínimo avance de actas para guardar nuevo snapshot
SNAPSHOT_THRESHOLD_PP = 0.5  # puntos porcentuales

# === MODELO DE ENCUESTAS (pre-elección) ===
# Half-life para ponderación temporal (días)
POLL_HALF_LIFE_DAYS = 21

# Pesos por calidad de encuestadora
POLLSTER_WEIGHTS = {
    "Ipsos":        1.00,
    "CPI":          1.00,
    "IEP":          0.95,
    "Datum":        0.90,
    "GfK":          0.90,
    "Vox Populi":   0.85,
}

# Pesos por tipo de encuesta
POLL_TYPE_WEIGHTS = {
    "simulacro":      1.10,
    "intencion_voto": 1.00,
}

# === CACHE TTL ===
ONPE_CACHE_TTL_SECONDS = 60
REGIONAL_CACHE_TTL_SECONDS = 60

# === ONPE API ===
ONPE_MAX_RETRIES = 3
ONPE_BACKOFF_SECONDS = [1, 3, 7]
