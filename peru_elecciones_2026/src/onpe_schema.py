# src/onpe_schema.py — Shared field name constants for ONPE API responses
# Both parse_totales() and _validate_onpe_response() import from here.
# If the API changes a field name, update it in one place only.

# participantes[].data[] — candidate-level fields
FIELD_CANDIDATE_NAME       = "nombreCandidato"
FIELD_CANDIDATE_PARTY      = "nombreAgrupacionPolitica"
FIELD_CANDIDATE_VOTES      = "totalVotosValidos"
FIELD_CANDIDATE_PCT_VALID  = "porcentajeVotosValidos"
FIELD_CANDIDATE_PCT_ISSUED = "porcentajeVotosEmitidos"

# totales.data — aggregate fields
# actasContabilizadas  = float percentage (e.g. 77.735)  ← the pct field
# contabilizadas       = int count (e.g. 72112)
FIELD_TOTALES_PCT_ACTAS       = "actasContabilizadas"   # percentage of actas counted
FIELD_TOTALES_COUNT           = "contabilizadas"        # absolute count of actas
FIELD_TOTALES_TOTAL           = "totalActas"
FIELD_TOTALES_UPDATED_AT      = "fechaActualizacion"
FIELD_TOTALES_VOTOS_EMITIDOS  = "totalVotosEmitidos"   # total emitted votes (includes blanks/nulls)
FIELD_TOTALES_VOTOS_VALIDOS   = "totalVotosValidos"    # total valid votes
FIELD_TOTALES_ENVIADAS_JEE    = "enviadasJee"          # absolute count of actas sent to JEE
FIELD_TOTALES_PCT_ENVIADAS_JEE = "actasEnviadasJee"    # percentage of actas sent to JEE

# Minimum candidates expected in a valid response
MIN_CANDIDATES = 5
