"""SHAP explanations: global drivers and per-customer 'why is this customer at risk'."""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def shap_values(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (log-odds contributions) for a pre-processing + tree-model pipeline.

    Positive value = pushes this customer's churn risk UP.
    """
    pre, model = pipeline.named_steps["pre"], pipeline.named_steps["model"]
    Xt = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out(), index=X.index)
    values = shap.TreeExplainer(model).shap_values(Xt)
    if isinstance(values, list):  # older shap: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:  # (rows, features, classes)
        values = values[:, :, 1]
    return pd.DataFrame(values, columns=Xt.columns, index=X.index)


def global_importance(shap_df: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Mean |SHAP| per feature: how much each feature moves predictions on average."""
    imp = shap_df.abs().mean().sort_values(ascending=False).head(top)
    return imp.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})


def top_reasons(shap_df: pd.DataFrame, k: int = 3) -> pd.Series:
    """Per customer: the k features pushing churn risk up the most, e.g.
    'months_to_end, price_off_peak_var_change_12m, margin_net_pow_ele'.
    Only positive contributions count (reasons FOR risk)."""
    vals = shap_df.to_numpy()
    cols = np.asarray(shap_df.columns)
    idx = np.argsort(-vals, axis=1)[:, :k]
    reasons = [", ".join(cols[i] for i in row if vals[r, i] > 0) for r, row in enumerate(idx)]
    return pd.Series(reasons, index=shap_df.index, name="top_reasons")
