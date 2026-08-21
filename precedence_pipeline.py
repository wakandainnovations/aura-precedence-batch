"""Statistical-precedence discovery batch job for audience-behavior series.

This computes Granger-style statistical precedence -- does series X's past values improve
prediction of series Y's future beyond Y's own history, at a given lag -- NOT causation.
Every log line, persisted row, and downstream UI string derived from this pipeline's output
must say "statistically precedes" or "associated with, lagged by N days", never "causes".

Standalone script: not part of AuraService or AuraMath. Connects directly to the shared
`aura` Postgres DB and reads AuraMath's entity_daily_vmi (F1) / entity_daily_behavior_features
(F3) tables. See README.md for how to run and schedule it.
"""

import contextlib
import io
import logging
import os
from collections import defaultdict
from datetime import datetime, timezone

import networkx as nx
import numpy as np
import pandas as pd
import psycopg2
import psycopg2.extras
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("precedence_pipeline")

DB_URL_ENV_VAR = "AURA_DB_URL"

MIN_DAYS_HISTORY = 21
MAX_LAG = 7
MIN_ENTITIES_FOR_EXPLORATORY_WARNING = 6
MIN_ENTITIES_PER_COHORT = 3
FDR_ALPHA = 0.10
MAX_CHAIN_HOPS = 5
TOP_N_CHAINS = 10
TARGET_SERIES = "daily_engagement_volume"


def get_connection():
    db_url = os.environ.get(DB_URL_ENV_VAR)
    if not db_url:
        raise RuntimeError(
            f"{DB_URL_ENV_VAR} is not set. Example: "
            "postgresql://user:password@localhost:5432/aura"
        )
    return psycopg2.connect(db_url)


def ensure_tables(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS causal_precedence_edges (
                id SERIAL PRIMARY KEY,
                from_series VARCHAR(64) NOT NULL,
                to_series VARCHAR(64) NOT NULL,
                lag_days INT NOT NULL,
                pooled_p_value DOUBLE PRECISION NOT NULL,
                fdr_q_value DOUBLE PRECISION NOT NULL,
                effect_size_r2 DOUBLE PRECISION NOT NULL,
                n_entities_supporting INT NOT NULL,
                cohort VARCHAR(128) NOT NULL,
                computed_at TIMESTAMP NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS causal_precedence_chains (
                id SERIAL PRIMARY KEY,
                cohort VARCHAR(128) NOT NULL,
                chain_json JSONB NOT NULL,
                path_score DOUBLE PRECISION NOT NULL,
                computed_at TIMESTAMP NOT NULL
            )
            """
        )
    conn.commit()


def load_qualifying_entity_ids(conn):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT entity_id, COUNT(DISTINCT day_index) AS n_days
            FROM entity_daily_vmi
            GROUP BY entity_id
            HAVING COUNT(DISTINCT day_index) >= %s
            ORDER BY entity_id
            """,
            (MIN_DAYS_HISTORY,),
        )
        rows = cur.fetchall()
    entity_ids = [r[0] for r in rows]
    logger.info(
        "Qualifying entities (>= %d days of entity_daily_vmi history): %d",
        MIN_DAYS_HISTORY, len(entity_ids),
    )
    if len(entity_ids) < MIN_ENTITIES_FOR_EXPLORATORY_WARNING:
        logger.warning(
            "!!! Only %d entities qualify (< %d). Statistical-precedence findings from this "
            "run are EXPLORATORY ONLY, not reliable at this scale. Continuing anyway so the "
            "pipeline stays testable end-to-end. !!!",
            len(entity_ids), MIN_ENTITIES_FOR_EXPLORATORY_WARNING,
        )
    return entity_ids


def load_entity_cohorts(conn, entity_ids):
    """Joint (industry, language) cohort key -- matches AuraMath's VmiComputationService
    CohortKey (used for cohort_zscore), not AudiencePatternServiceImpl's single-dimension
    (industry OR language) grouping. Nulls are normalized to 'UNKNOWN' rather than left as
    None so grouping stays well-defined."""
    if not entity_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, industry, language FROM managed_entities WHERE id = ANY(%s)",
            (entity_ids,),
        )
        rows = cur.fetchall()
    cohorts = {}
    for entity_id, industry, language in rows:
        ind = industry if industry else "UNKNOWN"
        lang = language if language else "UNKNOWN"
        cohorts[entity_id] = f"{ind}|{lang}"
    return cohorts


def load_entity_series(conn, entity_ids):
    """Returns {entity_id: DataFrame indexed by day_index}: the five base series plus one
    binary column per distinct content_intent value observed in that entity's own
    content_intent_mix history (a day gets 1 if that intent's count > 0 that day, else 0)."""
    if not entity_ids:
        return {}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT v.entity_id, v.day_index, v.daily_engagement_volume,
                   b.comment_velocity, b.net_sentiment_delta, b.spreader_tier_share,
                   b.cascade_depth, b.content_intent_mix
            FROM entity_daily_vmi v
            JOIN entity_daily_behavior_features b
              ON b.entity_id = v.entity_id AND b.day_index = v.day_index
            WHERE v.entity_id = ANY(%s)
            ORDER BY v.entity_id, v.day_index
            """,
            (entity_ids,),
        )
        rows = cur.fetchall()

    by_entity = defaultdict(list)
    for (entity_id, day_index, vol, comment_velocity, sentiment_delta,
         spreader_share, cascade_depth, intent_mix) in rows:
        by_entity[entity_id].append({
            "day_index": day_index,
            "daily_engagement_volume": vol,
            "comment_velocity": comment_velocity,
            "net_sentiment_delta": sentiment_delta,
            "spreader_tier_share": spreader_share,
            "cascade_depth": cascade_depth,
            "_intent_mix": intent_mix or {},
        })

    entity_series = {}
    for entity_id, day_rows in by_entity.items():
        if len(day_rows) < MIN_DAYS_HISTORY:
            logger.warning(
                "Entity %s has only %d joined VMI+behavior-feature days (< %d); skipping.",
                entity_id, len(day_rows), MIN_DAYS_HISTORY,
            )
            continue
        distinct_intents = sorted({
            intent for r in day_rows for intent, count in r["_intent_mix"].items() if count
        })
        records = []
        for r in day_rows:
            rec = {k: v for k, v in r.items() if k != "_intent_mix"}
            for intent in distinct_intents:
                rec[f"intent_{intent}"] = 1 if r["_intent_mix"].get(intent, 0) else 0
            records.append(rec)
        entity_series[entity_id] = (
            pd.DataFrame(records).set_index("day_index").sort_index()
        )
    return entity_series


def run_granger_tests(entity_series):
    """Per qualifying entity, for every ordered pair (X, Y) of its series where X != Y, run
    grangercausalitytests(data[[Y, X]], maxlag=7). Returns a flat list of per-(entity, x, y,
    lag) records with the ssr_ftest p-value and F-statistic."""
    records = []
    for entity_id, df in entity_series.items():
        series_names = list(df.columns)
        for x in series_names:
            for y in series_names:
                if x == y:
                    continue
                sub = df[[y, x]].dropna()
                if len(sub) < MIN_DAYS_HISTORY:
                    continue
                if sub[x].nunique() <= 1 or sub[y].nunique() <= 1:
                    continue  # granger test is singular/undefined on a constant series
                try:
                    # statsmodels prints a results dump by default regardless of the
                    # deprecated `verbose` kwarg's value; swallow stdout to keep this a
                    # batch job, not a console flood.
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = grangercausalitytests(sub, maxlag=MAX_LAG)
                except Exception as exc:
                    logger.debug(
                        "Granger test failed for entity %s, %s -> %s: %s", entity_id, x, y, exc
                    )
                    continue
                for lag in range(1, MAX_LAG + 1):
                    f_stat, p_value, df_denom, _df_num = result[lag][0]["ssr_ftest"]
                    records.append({
                        "entity_id": entity_id,
                        "x": x,
                        "y": y,
                        "lag": lag,
                        "p_value": p_value,
                        "f_stat": f_stat,
                        "df_denom": df_denom,
                    })
    return records


def fisher_pool(p_values):
    """Fisher's method for combining independent p-values testing the same hypothesis.
    chi2_stat = -2 * sum(ln(p_i)); df = 2*n; combined_p = 1 - chi2.cdf(chi2_stat, df)."""
    clipped = np.clip(np.asarray(list(p_values), dtype=float), 1e-300, 1.0)
    n = len(clipped)
    chi2_stat = -2.0 * float(np.sum(np.log(clipped)))
    df = 2 * n
    return float(1.0 - chi2.cdf(chi2_stat, df))


def partial_r2(f_stat, df_denom):
    """Approximation of the variance the lagged term adds over the autoregressive baseline:
    partial R^2 ~= F / (F + df_resid). This is a standard F-to-effect-size proxy, not an
    exact R^2."""
    return f_stat / (f_stat + df_denom)


def pool_by_cohort(granger_records, entity_cohort_map):
    """For each (X, Y, lag), pool contributing entities' p-values per (industry, language)
    cohort via Fisher's method. If a cohort has < 3 qualifying entities for that (X, Y, lag),
    pool globally across ALL entities instead and label the row cohort='ALL'."""
    df = pd.DataFrame(granger_records)
    if df.empty:
        return []
    df["cohort"] = df["entity_id"].map(entity_cohort_map).fillna("UNKNOWN|UNKNOWN")

    pooled_rows = []
    for (x, y, lag), grp in df.groupby(["x", "y", "lag"]):
        any_insufficient = False
        for cohort_name, cgrp in grp.groupby("cohort"):
            if len(cgrp) >= MIN_ENTITIES_PER_COHORT:
                pooled_rows.append({
                    "x": x, "y": y, "lag": int(lag), "cohort": cohort_name,
                    "pooled_p_value": fisher_pool(cgrp["p_value"]),
                    "n_entities_supporting": int(len(cgrp)),
                    "effect_size_r2": float(np.mean([
                        partial_r2(f, d) for f, d in zip(cgrp["f_stat"], cgrp["df_denom"])
                    ])),
                })
            else:
                any_insufficient = True
        if any_insufficient:
            pooled_rows.append({
                "x": x, "y": y, "lag": int(lag), "cohort": "ALL",
                "pooled_p_value": fisher_pool(grp["p_value"]),
                "n_entities_supporting": int(len(grp)),
                "effect_size_r2": float(np.mean([
                    partial_r2(f, d) for f, d in zip(grp["f_stat"], grp["df_denom"])
                ])),
            })
    return pooled_rows


def apply_fdr(pooled_rows):
    """One Benjamini-Hochberg FDR pass over every pooled p-value computed this run (not
    per-cohort), since that's the actual number of hypotheses tested. Keeps q < 0.10."""
    if not pooled_rows:
        return []
    pvals = [r["pooled_p_value"] for r in pooled_rows]
    _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
    for row, q in zip(pooled_rows, qvals):
        row["fdr_q_value"] = float(q)
    survivors = [r for r in pooled_rows if r["fdr_q_value"] < FDR_ALPHA]
    for r in survivors:
        logger.info(
            "%s statistically precedes %s, lagged by %d day(s) "
            "(cohort=%s, q=%.4f, n=%d entities) -- association, not causation.",
            r["x"], r["y"], r["lag"], r["cohort"], r["fdr_q_value"], r["n_entities_supporting"],
        )
    return survivors


def persist_edges(conn, survivors, cohorts_this_run):
    computed_at = datetime.now(timezone.utc)
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM causal_precedence_edges WHERE cohort = ANY(%s)",
            (list(cohorts_this_run),),
        )
        if survivors:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO causal_precedence_edges
                    (from_series, to_series, lag_days, pooled_p_value, fdr_q_value,
                     effect_size_r2, n_entities_supporting, cohort, computed_at)
                VALUES %s
                """,
                [
                    (r["x"], r["y"], r["lag"], r["pooled_p_value"], r["fdr_q_value"],
                     r["effect_size_r2"], r["n_entities_supporting"], r["cohort"], computed_at)
                    for r in survivors
                ],
            )
    conn.commit()
    return computed_at


def build_chains(survivors):
    """Per-cohort directed graph of surviving 'statistically precedes' edges. Finds simple
    paths of <= 5 hops ending at daily_engagement_volume, scored by product(1 - fdr_q_value)
    across the path's edges, and keeps the top 10 per cohort."""
    by_cohort = defaultdict(list)
    for r in survivors:
        by_cohort[r["cohort"]].append(r)

    chains_by_cohort = {}
    for cohort, edges in by_cohort.items():
        graph = nx.DiGraph()
        # When multiple lags survive for the same (x, y) pair, keep only the strongest
        # (lowest fdr_q_value) edge for path traversal/scoring -- the full multi-lag detail
        # is still in causal_precedence_edges.
        best_edge = {}
        for r in edges:
            key = (r["x"], r["y"])
            if key not in best_edge or r["fdr_q_value"] < best_edge[key]["fdr_q_value"]:
                best_edge[key] = r
        for (x, y), r in best_edge.items():
            graph.add_edge(x, y, lag=r["lag"], q=r["fdr_q_value"], effect_size=r["effect_size_r2"])

        if TARGET_SERIES not in graph:
            chains_by_cohort[cohort] = []
            continue

        scored_paths = []
        for source in graph.nodes():
            if source == TARGET_SERIES:
                continue
            for path in nx.all_simple_paths(graph, source, TARGET_SERIES, cutoff=MAX_CHAIN_HOPS):
                score = 1.0
                chain = []
                for a, b in zip(path[:-1], path[1:]):
                    edata = graph.get_edge_data(a, b)
                    score *= (1.0 - edata["q"])
                    chain.append({
                        "from": a, "to": b, "lag": edata["lag"],
                        "q": edata["q"], "effectSize": edata["effect_size"],
                    })
                scored_paths.append({"chain": chain, "path_score": score})

        scored_paths.sort(key=lambda p: p["path_score"], reverse=True)
        chains_by_cohort[cohort] = scored_paths[:TOP_N_CHAINS]
    return chains_by_cohort


def print_chains(chains_by_cohort):
    for cohort, chains in chains_by_cohort.items():
        print(
            f"\n=== Top statistical-precedence chains -> {TARGET_SERIES} "
            f"(cohort={cohort}) ==="
        )
        if not chains:
            print("  (no chains found)")
            continue
        for i, c in enumerate(chains, 1):
            path_desc = " -> ".join(
                [c["chain"][0]["from"]] + [step["to"] for step in c["chain"]]
            )
            print(f"  #{i} score={c['path_score']:.4f}: {path_desc}")
            for step in c["chain"]:
                print(
                    f"       {step['from']} statistically precedes {step['to']} "
                    f"lagged by {step['lag']}d (q={step['q']:.4f}, "
                    f"effect_size_r2={step['effectSize']:.4f})"
                )


def persist_chains(conn, chains_by_cohort, computed_at, cohorts_this_run):
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM causal_precedence_chains WHERE cohort = ANY(%s)",
            (list(cohorts_this_run),),
        )
        rows = [
            (cohort, psycopg2.extras.Json(c["chain"]), c["path_score"], computed_at)
            for cohort, chains in chains_by_cohort.items()
            for c in chains
        ]
        if rows:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO causal_precedence_chains (cohort, chain_json, path_score, computed_at)
                VALUES %s
                """,
                rows,
            )
    conn.commit()


def main():
    conn = get_connection()
    try:
        ensure_tables(conn)
        entity_ids = load_qualifying_entity_ids(conn)
        if not entity_ids:
            logger.warning("No qualifying entities found. Nothing to do.")
            return

        entity_cohort_map = load_entity_cohorts(conn, entity_ids)
        entity_series = load_entity_series(conn, entity_ids)
        if not entity_series:
            logger.warning("No entities had a complete VMI+behavior-feature join. Nothing to do.")
            return

        logger.info(
            "Running Granger-style precedence tests (maxlag=%d) across %d entities...",
            MAX_LAG, len(entity_series),
        )
        granger_records = run_granger_tests(entity_series)
        logger.info(
            "Computed %d entity-level (x, y, lag) precedence test results.", len(granger_records)
        )

        pooled_rows = pool_by_cohort(granger_records, entity_cohort_map)
        logger.info(
            "Pooled into %d (x, y, lag, cohort) hypotheses via Fisher's method.", len(pooled_rows)
        )

        survivors = apply_fdr(pooled_rows)
        logger.info(
            "%d/%d hypotheses survive FDR q < %.2f.", len(survivors), len(pooled_rows), FDR_ALPHA
        )

        cohorts_this_run = set(entity_cohort_map.values()) | {"ALL"}
        computed_at = persist_edges(conn, survivors, cohorts_this_run)
        logger.info("Persisted %d surviving edges to causal_precedence_edges.", len(survivors))

        chains_by_cohort = build_chains(survivors)
        print_chains(chains_by_cohort)
        persist_chains(conn, chains_by_cohort, computed_at, cohorts_this_run)
        total_chains = sum(len(c) for c in chains_by_cohort.values())
        logger.info("Persisted %d chains to causal_precedence_chains.", total_chains)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
