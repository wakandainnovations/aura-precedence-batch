import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2 as scipy_chi2
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from precedence_pipeline import fisher_pool  # noqa: E402


def test_injected_lagged_relationship_is_detected():
    """Y[t] depends on X[t-2] plus noise; a granger test on (Y, X) at maxlag=3 should find
    a significant ssr_ftest p-value at lag 2 (X statistically precedes Y by 2 days)."""
    rng = np.random.default_rng(42)
    n = 200
    x = rng.normal(size=n)
    noise = rng.normal(scale=0.1, size=n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.8 * x[t - 2] + noise[t]
    df = pd.DataFrame({"y": y, "x": x}).iloc[5:].reset_index(drop=True)  # drop warm-up rows

    result = grangercausalitytests(df[["y", "x"]], maxlag=3)
    p_value_lag2 = result[2][0]["ssr_ftest"][1]

    assert p_value_lag2 < 0.01


def test_fdr_correction_reduces_survivor_count():
    """3 true-signal p-values, 5 spurious-but-<0.05 p-values, and 12 clearly-non-significant
    p-values -- fixed (non-random) so the test can't flake. Raw p < 0.05 flags 8 hypotheses;
    BH correction should only keep the 3 true signals."""
    p_values = (
        [1e-6, 1e-5, 1e-4]
        + [0.03, 0.035, 0.04, 0.045, 0.048]
        + list(np.linspace(0.5, 0.9, 12))
    )
    raw_significant = sum(1 for p in p_values if p < 0.05)
    _, qvals, _, _ = multipletests(p_values, method="fdr_bh")
    corrected_significant = sum(1 for q in qvals if q < 0.05)

    assert raw_significant == 8
    assert corrected_significant == 3
    assert corrected_significant < raw_significant


def test_fishers_method_matches_hand_computation():
    p1, p2, p3 = 0.04, 0.02, 0.5
    expected_chi2_stat = -2.0 * (math.log(p1) + math.log(p2) + math.log(p3))
    expected_df = 6
    expected_combined_p = 1.0 - scipy_chi2.cdf(expected_chi2_stat, expected_df)

    combined_p = fisher_pool([p1, p2, p3])

    assert combined_p == pytest.approx(expected_combined_p, rel=1e-9)
