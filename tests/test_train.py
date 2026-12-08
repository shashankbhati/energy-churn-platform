import numpy as np
import pandas as pd
import pytest

from energy_churn.explain import global_importance, shap_values, top_reasons
from energy_churn.train import (
    build_lgbm,
    build_logreg,
    cross_validate,
    feature_columns,
    split,
    summarize_cv,
)


@pytest.fixture(scope="module")
def data():
    """Synthetic gold-like table: churn driven by `price_change`, with NaNs and rare categories."""
    rng = np.random.default_rng(1)
    n = 1500
    CHANNELS = ["web", "partner", "unknown", "tiny"]
    price_change = rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "id": [f"c{i}" for i in range(n)],
            "reference_date": pd.Timestamp("2016-01-01"),
            "price_change": price_change,
            "tenure_months": rng.integers(1, 120, n).astype(float),
            "channel_sales": rng.choice(CHANNELS, n, p=[.5, .3, .19, .01]),
            "origin_up": rng.choice(["a", "b"], n),
            "churn": (rng.random(n) < 1 / (1 + np.exp(-(2 * price_change - 2.5)))).astype(int),
        }
    )  # fmt: skip
    df.loc[::17, "tenure_months"] = np.nan  # missing values must not break either model
    return df


def test_feature_columns_exclude_ids_and_label(data):
    num, cat = feature_columns(data)
    assert set(num) == {"price_change", "tenure_months"}
    assert cat == ["channel_sales", "origin_up"]


@pytest.mark.parametrize("builder", [build_logreg, build_lgbm])
def test_models_learn_signal_and_survive_unseen_category(data, builder):
    num, cat = feature_columns(data)
    train, test = split(data)
    model = builder(num, cat).fit(train[num + cat], train["churn"])

    test = test.copy()
    test.loc[test.index[0], "channel_sales"] = "brand_new_channel"  # unseen at training
    p = model.predict_proba(test[num + cat])[:, 1]

    assert np.all((p >= 0) & (p <= 1))
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(test["churn"], p) > 0.75


def test_cross_validate_and_summary(data):
    num, cat = feature_columns(data)
    cv = cross_validate(lambda: build_logreg(num, cat), data[num + cat], data["churn"], 3)
    assert len(cv) == 3
    summary = summarize_cv(cv)
    assert 0.5 < summary["cv_roc_auc_mean"] <= 1.0


def test_shap_explanations(data):
    num, cat = feature_columns(data)
    model = build_lgbm(num, cat, n_estimators=50).fit(data[num + cat], data["churn"])
    X = data[num + cat].head(50)

    sv = shap_values(model, X)
    assert sv.shape[0] == 50
    assert global_importance(sv).iloc[0]["feature"] == "price_change"  # the true driver

    reasons = top_reasons(sv, k=2)
    assert len(reasons) == 50
    high_risk = model.predict_proba(X)[:, 1].argmax()
    assert "price_change" in reasons.iloc[high_risk]
