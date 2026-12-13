import numpy as np
import pandas as pd
import pytest

from energy_churn.monitoring import (
    psi,
    psi_categorical,
    psi_from_shares,
    psi_report,
    psi_status,
    schema_check,
)

rng = np.random.default_rng(0)
BASE = rng.normal(100, 10, 20_000)


# --- your formula -------------------------------------------------------------
def test_psi_from_shares_hand_computed():
    # (0.6-0.5)*ln(0.6/0.5) + (0.4-0.5)*ln(0.4/0.5) = 0.01823 + 0.02231
    assert psi_from_shares(np.array([0.5, 0.5]), np.array([0.6, 0.4])) == pytest.approx(
        0.040546, abs=1e-5
    )


def test_psi_identical_distributions_is_zero():
    assert psi_from_shares(np.array([0.2, 0.3, 0.5]), np.array([0.2, 0.3, 0.5])) == 0.0


# --- numeric PSI ----------------------------------------------------------------
def test_psi_same_population_is_stable():
    assert psi(BASE, rng.normal(100, 10, 20_000)) < 0.02


def test_psi_detects_shift():
    # For a normal shift of d standard deviations, PSI is roughly d^2.
    assert psi_status(psi(BASE, rng.normal(104, 10, 20_000))) == "moderate"  # +0.4 std
    assert psi_status(psi(BASE, rng.normal(110, 10, 20_000))) == "significant"  # +1 std


def test_psi_missing_values_are_their_own_bin():
    current = BASE.copy()
    current[:6000] = np.nan  # 30% suddenly missing (e.g. a broken upstream column)
    assert psi(BASE, current) > 0.25


def test_psi_handles_constant_column():
    assert psi(np.zeros(100), np.zeros(100)) == 0.0


# --- categorical PSI ----------------------------------------------------------
def test_psi_categorical_new_category_is_drift():
    base = pd.Series(["web"] * 500 + ["partner"] * 500)
    now = pd.Series(["web"] * 400 + ["partner"] * 300 + ["new_portal"] * 300)
    assert psi_categorical(base, base) == 0.0
    assert psi_categorical(base, now) > 0.25


# --- report + schema ----------------------------------------------------------------
def test_psi_report_sorted_worst_first():
    base = pd.DataFrame({"a": BASE[:5000], "b": BASE[:5000], "c": ["x", "y"] * 2500})
    now = pd.DataFrame({"a": BASE[:5000] + 20, "b": BASE[5000:10000], "c": ["x", "y"] * 2500})
    rep = psi_report(base, now, ["a", "b"], ["c"])
    assert rep.iloc[0]["feature"] == "a" and rep.iloc[0]["status"] == "significant"
    assert set(rep.columns) >= {"psi", "status", "missing_baseline", "missing_current"}


def test_schema_check():
    assert schema_check(["a", "b", "c"], ["a", "c", "d"]) == {"missing": ["b"], "unexpected": ["d"]}
