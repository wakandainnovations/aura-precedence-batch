# aura-precedence-batch

Standalone batch job that discovers **statistical precedence** chains among audience-behavior
series. It is not part of AuraService or AuraMath — it connects directly to the shared `aura`
Postgres database, reading AuraMath's `entity_daily_vmi` (F1) and `entity_daily_behavior_features`
(F3) tables.

## What this computes (and what it does not)

This pipeline runs Granger-style statistical precedence tests: does series X's past values
improve prediction of series Y's future beyond Y's own history, at a given lag? That is an
association test, not a causal one. Confounding, reverse causation via a third factor, and
coincidental co-movement can all produce a "statistically precedes" result.

**Every log line, persisted row, and any UI text built from this data must say "statistically
precedes" or "associated with, lagged by N days" — never "causes".**

## Pipeline

1. Load per-entity daily series (>= 21 days of `entity_daily_vmi` history required):
   `daily_engagement_volume`, `comment_velocity`, `net_sentiment_delta`, `spreader_tier_share`,
   `cascade_depth`, plus one binary daily series per distinct `content_intent` value observed in
   that entity's `content_intent_mix` JSON.
2. Run `statsmodels.tsa.stattools.grangercausalitytests` (maxlag=7) for every ordered series pair,
   per entity.
3. Pool per-entity p-values via Fisher's method, grouped by `(industry, language)` cohort (falling
   back to a global `'ALL'` pool when a cohort has fewer than 3 supporting entities for a given
   pair/lag).
4. Apply one Benjamini-Hochberg FDR correction pass across every pooled p-value from the run;
   keep `fdr_q_value < 0.10`. Also computes an approximate effect-size R² (`F / (F + df_resid)`)
   per surviving edge.
5. Persists surviving edges to `causal_precedence_edges` (delete-and-replace by cohort, so re-runs
   are idempotent).
6. Builds a directed graph of surviving edges per cohort and finds the top 10 simple paths
   (<= 5 hops) ending at `daily_engagement_volume`, scored by `product(1 - fdr_q_value)` across
   each path's edges. Persists to `causal_precedence_chains`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Connection string is read from an environment variable, never hardcoded:

```bash
export AURA_DB_URL="postgresql://user:password@localhost:5432/aura"
python precedence_pipeline.py
```

If fewer than ~6 entities qualify (>= 21 days of history), the script prints a loud warning that
findings are exploratory only, but still runs end-to-end so the pipeline stays testable.

## Scheduling

Intended to run **weekly**. `entity_daily_vmi` accumulates one new `day_index` per entity per day
at most, so re-running more often than weekly does not meaningfully change the input data — it
just burns compute. Example crontab entry (Monday 03:00):

```
0 3 * * 1 AURA_DB_URL="postgresql://user:password@localhost:5432/aura" /path/to/.venv/bin/python /path/to/precedence_pipeline.py >> /var/log/aura-precedence-batch.log 2>&1
```

## Tests

```bash
pytest
```
