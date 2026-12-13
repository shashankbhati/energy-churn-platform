"""Batch scoring: churn score, contact decision and top reasons for every customer."""

import pandas as pd
from sklearn.pipeline import Pipeline

from energy_churn.explain import shap_values, top_reasons


def score_customers(
    model: Pipeline,
    features: pd.DataFrame,
    feature_cols: list[str],
    threshold: float,
    model_version: str,
    with_reasons: bool = True,
) -> pd.DataFrame:
    """One row per customer, ready for the CRM.

    risk_decile 1 = the 10% highest scores this month. `contact` uses the threshold that
    was chosen from campaign economics at training time (stored on the model version).
    """
    X = features[feature_cols]
    score = model.predict_proba(X)[:, 1]
    out = pd.DataFrame(
        {
            "id": features["id"].to_numpy(),
            "reference_date": features["reference_date"].to_numpy(),
            "churn_score": score,
            "contact": score >= threshold,
        },
        index=features.index,
    )
    rank = out["churn_score"].rank(ascending=False, method="first")
    out["risk_decile"] = ((rank - 1) * 10 // len(out) + 1).astype(int)
    if with_reasons:
        out["top_reasons"] = top_reasons(shap_values(model, X), k=3)
    out["model_version"] = str(model_version)
    return out.reset_index(drop=True)
