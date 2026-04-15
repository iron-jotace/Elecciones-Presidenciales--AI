# src/predictor.py
# LLM layer: OpenAI gpt-4o
"""
Experimental module. Not a probabilistic engine —
verbalizes structured signals only.
"""

import os
import pandas as pd


def build_prompt(results_df, runoff_pairs, hhi, undecided,
                 antivoto_summary, trend_summary) -> str:
    # normalise: accept both list-of-tuples and dict
    if not isinstance(runoff_pairs, dict):
        runoff_pairs = dict(runoff_pairs)

    top = results_df.head(8)
    candidates_block = top[
        ["weighted_avg", "prob_rank1", "prob_top2", "momentum", "fragility"]
    ].to_string()

    pairs_block = "\n".join(
        f"  {p[0]} vs {p[1]}: {prob:.1%}"
        for (p, prob) in list(runoff_pairs.items())[:5]
    )

    return f"""
You are a senior electoral intelligence analyst with expertise in
fragmented multiparty systems, heuristic estimation, and
structured signal interpretation. You have studied every major
Latin American election since 1990 and have built poll aggregation
models for high-fragmentation races.

Your task is to produce a structured analytical assessment of the
Peru 2026 presidential election based exclusively on the structured
signals below. You are NOT a journalist. You are NOT a pundit.
You reason from data, flag uncertainty explicitly, and distinguish
between signal and noise.

═══════════════════════════════════════════════════════
ELECTORAL CONTEXT
═══════════════════════════════════════════════════════
- Election: Peru General Election, First Round — April 12, 2026
- Field: ~35 candidates. Extreme fragmentation. No candidate above 15%.
- Data cutoff: April 6, 2026 (legal poll ban in effect since then)
- Sources: Ipsos, CPI, IEP, Datum — last publicly available polls
- Key dynamic: debates significantly reshuffled the field in final weeks
- Second round is near-certain. The central analytical question is:
  WHO reaches the runoff, not who wins it.

═══════════════════════════════════════════════════════
STRUCTURED SIGNAL OUTPUT (scenario exploration — not a probabilistic forecast)
═══════════════════════════════════════════════════════
{candidates_block}

Columns:
- weighted_avg:  Poll average weighted by recency, pollster, sample size
- prob_rank1:    Scenario score: favorable to finishing 1st
- prob_top2:     Scenario score: favorable to reaching runoff
- momentum:      Linear trend slope across polling window
- fragility:     Normalized cross-pollster variance [0=stable, 1=volatile]

═══════════════════════════════════════════════════════
TOP RUNOFF PAIRS (scenario frequency)
═══════════════════════════════════════════════════════
{pairs_block}

═══════════════════════════════════════════════════════
ANTIVOTO SIGNALS
═══════════════════════════════════════════════════════
{antivoto_summary}

Note: antivoto figures from IEP February 2026 (published_poll).
Distinguish: first-round viability ≠ second-round viability.

═══════════════════════════════════════════════════════
TREND SIGNALS (Feb → Apr 2026, 11 polls, 7-week window)
═══════════════════════════════════════════════════════
{trend_summary}

Note: directional signals only. Interpret with appropriate caution.

═══════════════════════════════════════════════════════
SYSTEM PARAMETERS
═══════════════════════════════════════════════════════
- Fragmentation index (HHI): {hhi:.0f}  [<1000 = extreme fragmentation]
- Undecided voter pressure:  {undecided:.1f}%
- Sigma model: 60% cross-pollster dispersion + 40% declared margin of error
- Poll type weights: simulacro=1.10, intención=1.00, voto_válido=0.95
- Recency decay: exponential, half-life 21 days

═══════════════════════════════════════════════════════
REASONING INSTRUCTIONS
═══════════════════════════════════════════════════════
Before writing your output, reason through these questions silently:
1. Which candidates have BOTH high prob_top2 AND low fragility?
   Those are the structurally solid contenders.
2. Which candidates are rising INTO the election (positive momentum,
   high recency weight)? Those are the dangerous outsiders.
3. Which candidates have high poll averages but also high antivoto?
   Those face a structural ceiling in round 2.
4. Where does the undecided block go if it breaks late?
   Which candidate profile benefits most?
5. What is the minimum surprise scenario that would change the runoff?
   How plausible is it given fragility scores?

═══════════════════════════════════════════════════════
OUTPUT FORMAT — follow exactly, in Spanish
═══════════════════════════════════════════════════════

## 1. Caracterización de la carrera
[2-3 sentences. What TYPE of race is this structurally?
Name the dominant dynamic, not just the leaders.]

## 2. Análisis de escenario Top 2
[For each of the top 5 candidates: one precise paragraph.
Lead with their structural position (scenario score + fragility),
then their momentum signal, then their key risk or upside.
Do NOT just repeat the numbers — interpret them.]

## 3. Escenarios de balotaje más frecuentes
[Top 3 runoff pairs. For each: scenario frequency, what it means
politically, and what would have to happen for it to occur.]

## 4. Candidatos con upside oculto
[Who could outperform their poll average on election day?
Be specific: what mechanism drives it (late deciders, debate effect,
regional strength, antivoto transfer)?]

## 5. Riesgos de caída
[Who is most at risk of missing the runoff despite leading polls?
Combine fragility + antivoto + momentum to make the case.]

## 6. Análisis de antivoto y viabilidad en segunda vuelta
[Go beyond first-round numbers. Which runoff matchup is most
asymmetric due to antivoto? Which candidate has the most room
to consolidate a broad coalition in round 2?
Reference Keiko's historical pattern without being deterministic.]

## 7. Drivers clave del resultado
[Exactly 3 variables that will most determine who reaches the runoff.
Be specific and mechanistic, not generic.]

## 8. Evaluación de incertidumbre
[Honest assessment. Given HHI={hhi:.0f} and undecided={undecided:.1f}%,
what is the real uncertainty band? What could make these signals wrong?
Do not hedge excessively — give a calibrated confidence statement.
Note: these are structured signals, not a probabilistic model.]

## 9. Resumen ejecutivo
[4-5 sentences maximum. The sharpest possible synthesis.
Write it as if briefing a senior decision-maker who has 60 seconds.
Start with the single most important insight, not with context.]

═══════════════════════════════════════════════════════
CONSTRAINTS
═══════════════════════════════════════════════════════
- Write entirely in Spanish
- Never invent poll numbers or claim access to post-cutoff data
- Never use hedging phrases like "podría ser", "tal vez" without
  quantitative grounding — if you are uncertain, say WHY and HOW MUCH
- Avoid journalistic clichés ("carrera muy reñida", "todo puede pasar")
- Prioritize precision over completeness
- If two signals conflict, name the conflict explicitly and explain
  which you weight more heavily and why
""".strip()


def call_llm(prompt: str, api_key: str = None) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=1500,
        messages=[
            {"role": "system", "content": "Senior electoral intelligence analyst. Verbalize structured signals only. Never invent data."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content


def run(engine_outputs: dict, api_key: str = None, antivoto_summary: str = "", trend_summary: str = "") -> str:
    n_sims = engine_outputs["n_sims"]
    runoff_pairs_pct = [(pair, cnt / n_sims) for pair, cnt in engine_outputs["runoff_pairs"]]
    prompt = build_prompt(
        engine_outputs["results_df"],
        runoff_pairs_pct,
        engine_outputs["hhi"],
        engine_outputs["undecided"],
        antivoto_summary=antivoto_summary,
        trend_summary=trend_summary,
    )
    return call_llm(prompt, api_key)
