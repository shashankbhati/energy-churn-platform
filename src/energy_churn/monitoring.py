"""Monitoring: input drift (PSI), score drift, schema and missing-value checks.

PSI (Population Stability Index) compares the distribution of a feature in a baseline
(the data the model was trained on) with the current month:
    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%)
Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.

Runs on pandas (fine for ~1e5 customers). For millions, compute the bin edges with
Spark's approxQuantile and the bin counts with a groupBy instead.
"""

import numpy as np
import pandas as pd

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def _shares_numeric(expected: np.ndarray, actual: np.ndarray, bins: int):
    """Share of rows per bin, bins = quantiles of the EXPECTED data, + one bin for missing."""
    e_nan, a_nan = np.isnan(expected), np.isnan(actual)
    if (~e_nan).any():
        inner = np.unique(np.quantile(expected[~e_nan], np.linspace(0, 1, bins + 1)))[1:-1]
    else:
        inner = np.array([])
    edges = np.concatenate([[-np.inf], inner, [np.inf]])  # open ends catch new extremes

    e_counts = np.append(np.histogram(expected[~e_nan], edges)[0], e_nan.sum())
    a_counts = np.append(np.histogram(actual[~a_nan], edges)[0], a_nan.sum())
    return e_counts / len(expected), a_counts / len(actual)


def _shares_categorical(expected: pd.Series, actual: pd.Series):
    e = expected.fillna("<null>").value_counts(normalize=True)
    a = actual.fillna("<null>").value_counts(normalize=True)
    cats = e.index.union(a.index)  # a brand-new category counts as drift too
    return e.reindex(cats, fill_value=0).to_numpy(), a.reindex(cats, fill_value=0).to_numpy()


def psi_from_shares(e_share: np.ndarray, a_share: np.ndarray, eps: float = 1e-4) -> float:
    """PSI = sum of (actual% - expected%) * ln(actual% / expected%).

    eps avoids log(0) / division by zero when a bin is empty in one of the two.
    """
    e_share = np.clip(e_share, eps, None)
    a_share = np.clip(a_share, eps, None)
    difference = a_share - e_share
    log_ratio = np.log(a_share / e_share)
    return float(np.sum(difference * log_ratio))


def psi(expected, actual, bins: int = 10) -> float:
    """PSI for one numeric feature (NaN = its own bin, so a rise in missing values shows)."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    return psi_from_shares(*_shares_numeric(e, a, bins))


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    return psi_from_shares(*_shares_categorical(expected, actual))


def psi_status(value: float) -> str:
    if value >= PSI_SIGNIFICANT:
        return "significant"
    if value >= PSI_MODERATE:
        return "moderate"
    return "stable"


def psi_report(
    baseline: pd.DataFrame, current: pd.DataFrame, numeric: list[str], categorical: list[str]
) -> pd.DataFrame:
    """One row per feature: PSI, status, and missing rate then vs now. Worst first."""
    rows = []
    for col in numeric + categorical:
        value = (
            psi(baseline[col], current[col])
            if col in numeric
            else psi_categorical(baseline[col], current[col])
        )
        rows.append(
            {
                "feature": col,
                "psi": value,
                "status": psi_status(value),
                "missing_baseline": float(baseline[col].isna().mean()),
                "missing_current": float(current[col].isna().mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def schema_check(expected_cols: list[str], actual_cols: list[str]) -> dict[str, list[str]]:
    """Columns the model needs that are missing now, and unexpected new ones."""
    return {
        "missing": sorted(set(expected_cols) - set(actual_cols)),
        "unexpected": sorted(set(actual_cols) - set(expected_cols)),
    }
