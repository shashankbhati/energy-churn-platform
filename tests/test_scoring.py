import datetime as dt

import numpy as np
import pandas as pd
import pytest

from energy_churn.promotion import should_promote
from energy_churn.scoring import score_customers
from energy_churn.simulate import simulate_next_month
from energy_churn.train import build_lgbm, feature_columns


# --- batch scoring --------------------------------------------------------------
@pytest.fixture(scope="module")
def scored():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "id": [f"c{i}" for i in range(n)],
            "reference_date": pd.Timestamp("2016-01-01"),
            "price_change": x,
            "tenure_months": rng.integers(1, 100, n).astype(float),
            "channel_sales": rng.choice(["web", "partner"], n),
            "churn": (rng.random(n) < 1 / (1 + np.exp(-(2 * x - 2)))).astype(int),
        }
    )
    num, cat = feature_columns(df)
    model = build_lgbm(num, cat, n_estimators=30).fit(df[num + cat], df["churn"])
    return score_customers(model, df, num + cat, threshold=0.5, model_version="3")


def test_scores_one_row_per_customer(scored):
    assert len(scored) == 400 and scored["id"].is_unique
    assert scored["churn_score"].between(0, 1).all()
    assert (scored["model_version"] == "3").all()


def test_contact_follows_threshold(scored):
    assert (scored["contact"] == (scored["churn_score"] >= 0.5)).all()


def test_risk_deciles(scored):
    assert sorted(scored["risk_decile"].unique()) == list(range(1, 11))
    top = scored.loc[scored["risk_decile"] == 1, "churn_score"].min()
    rest = scored.loc[scored["risk_decile"] > 1, "churn_score"].max()
    assert top >= rest


def test_reasons_present(scored):
    assert scored["top_reasons"].str.len().gt(0).any()


# --- champion / challenger gate ---------------------------------------------------
CHAMP = {"pr_auc": 0.36, "roc_auc": 0.72, "lift_top10": 3.6}


def test_promote_when_clearly_better():
    assert should_promote(CHAMP, {"pr_auc": 0.38, "roc_auc": 0.73, "lift_top10": 3.7}).promote


def test_no_promotion_for_noise_level_gain():
    assert not should_promote(CHAMP, {"pr_auc": 0.362, "roc_auc": 0.73, "lift_top10": 3.7}).promote


def test_no_promotion_if_guard_metric_drops():
    d = should_promote(CHAMP, {"pr_auc": 0.40, "roc_auc": 0.65, "lift_top10": 3.7})
    assert not d.promote and "roc_auc" in d.reason


# --- simulation ---------------------------------------------------------------
def test_simulate_next_month():
    gold = pd.DataFrame(
        {
            "reference_date": [pd.Timestamp("2016-01-01")] * 1000,
            "tenure_months": 10,
            "months_to_end": 5,
            "months_since_modif_prod": [np.nan, 3.0] * 500,
            "months_since_renewal": 6,
            **{f"price_{p}_var_mean_12m": 0.1 for p in ["off_peak", "peak", "mid_peak"]},
            **{f"price_{p}_var_mean_3m": 0.1 for p in ["off_peak", "peak", "mid_peak"]},
            **{f"price_{p}_var_change_12m": 0.0 for p in ["off_peak", "peak", "mid_peak"]},
        }
    )
    sim = simulate_next_month(gold, price_increase=0.1, share_affected=0.4)
    assert (sim["reference_date"] == dt.date(2016, 2, 1)).all()  # a date, not a timestamp
    assert (sim["tenure_months"] == 11).all() and (sim["months_to_end"] == 4).all()
    assert sim["months_since_modif_prod"].isna().sum() == 500  # missing stays missing
    hit = sim["simulated_price_letter"]
    assert 0.3 < hit.mean() < 0.5
    assert sim.loc[hit, "price_off_peak_var_mean_3m"].iloc[0] == pytest.approx(0.11)
    assert (sim.loc[~hit, "price_off_peak_var_mean_3m"] == 0.1).all()
    assert gold["tenure_months"].iloc[0] == 10  # input not mutated
