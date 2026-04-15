# Peru Elecciones 2026 — Intelligence Engine

Motor de inteligencia electoral para seguimiento de la primera vuelta 
y proyección hacia segunda vuelta.

## Instalación

```bash
pip install -r requirements.txt
cp .env.example .env  # añadir OPENAI_API_KEY
streamlit run app.py
```

## Módulos

| Módulo | Descripción | Estado |
|--------|-------------|--------|
| `src/normalizer.py` | Ingesta y normalización de encuestas | Producción |
| `src/features.py` | Agregación ponderada y señales | Producción |
| `src/monte_carlo.py` | Simulación de escenarios | Experimental |
| `src/onpe_scraper.py` | Datos ONPE en tiempo real | Producción |
| `src/regional.py` | Resultados por departamento | Producción |
| `src/predictor.py` | Capa LLM de interpretación | Experimental |
| `src/antivoto.py` | Análisis de antivoto | V2 |
| `src/trends.py` | Tendencias de encuestas | V2 |

## Supuestos del modelo

Todos los supuestos están centralizados en `config.py`:
- Ponderación Datum/Ipsos: 0.6/0.4
- Half-life encuestas: 21 días
- Threshold snapshots ONPE: 0.5pp

## Niveles de output

- **Descriptivo** — resultados ONPE, mapa regional
- **Proyección anclada** — Opción D con Datum×0.6 + Ipsos×0.4
- **Estimación heurística** — simulador de balotaje
- **Experimental** — Monte Carlo, predictor LLM

> El predictor LLM no es un motor probabilístico independiente — verbaliza señales estructuradas del sistema principal.

## Roadmap v2 (segunda vuelta)

- [ ] Normalización de universos de encuestas
- [ ] Fecha fieldwork en lugar de publicación
- [ ] House effects por encuestadora
- [ ] Monte Carlo multivariante con correlación
- [ ] Tendencias con regresión ponderada
- [ ] Modelo específico Keiko vs RLA
- [ ] Tests unitarios

## Fuentes de datos

- Datum Internacional — conteo rápido al 100%
- Transparencia/Ipsos — conteo rápido al 95.7%
- ONPE oficial — resultadoelectoral.onpe.gob.pe
- IEP, CPI, GfK — encuestas pre-elección
