import numpy as np
import pytest

from energy_churn.evaluate import (
    calibration_table,
    campaign_profit_table,
    classification_metrics,
    lift_at,
    lift_table,
    precision_at,
)

# 10 customers, 2 churners, perfectly ranked by score.
Y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
S = np.linspace(0.9, 0.0, 10)


def test_precision_and_lift_at_top_fraction():
    assert precision_at(Y, S, 0.2) == 1.0  # top 2 are both churners
    assert lift_at(Y, S, 0.2) == pytest.approx(5.0)  # 100% vs 20% base rate


def test_random_scores_have_lift_near_one():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.1, 50_000)
    assert lift_at(y, rng.random(50_000), 0.1) == pytest.approx(1.0, abs=0.1)


def test_classification_metrics_perfect_ranking():
    m = classification_metrics(Y, S)
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0


def test_lift_table_captures_all_churners():
    t = lift_table(Y, S, bins=5)
    assert t["cum_churners_captured"].iloc[-1] == pytest.approx(1.0)
    assert t["lift"].iloc[0] == pytest.approx(5.0)


def test_calibration_table_bins():
    t = calibration_table(Y, S, bins=5)
    assert len(t) == 5 and t["customers"].sum() == 10


# --- your function ------------------------------------------------------------
def test_campaign_profit_table():
    value = np.full(10, 200.0)  # every customer worth 200 EUR
    t = campaign_profit_table(
        Y, S, value, contact_cost=10, offer_cost=20, save_rate=0.5, depths=(0.2, 1.0)
    ).set_index("depth")

    # Top 20% = 2 customers, both churners: save half of 2 x 200 = 200; cost 2 x 30 = 60
    assert t.loc[0.2, "saved_value"] == pytest.approx(200.0)
    assert t.loc[0.2, "cost"] == pytest.approx(60.0)
    assert t.loc[0.2, "profit"] == pytest.approx(140.0)
    assert t.loc[0.2, "precision"] == 1.0

    # Contact everyone: same 200 saved, but now 10 x 30 = 300 cost -> loss
    assert t.loc[1.0, "profit"] == pytest.approx(-100.0)
    assert t.loc[1.0, "recall"] == 1.0
