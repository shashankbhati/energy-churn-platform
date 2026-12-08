"""Model definitions and cross-validation.

Both models are full sklearn Pipelines (preprocessing + model), so the registered MLflow
model is a single artifact: the scoring job feeds it raw gold columns, nothing else.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from energy_churn.evaluate import classification_metrics
from energy_churn.features import CATEGORICAL_COLS

ID_COLS = ["id", "reference_date"]
LABEL = "churn"
RANDOM_STATE = 42


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(numeric, categorical) feature names: everything except ids and the label."""
    cat = [c for c in CATEGORICAL_COLS if c in df.columns]
    num = [c for c in df.columns if c not in {*ID_COLS, LABEL, *cat}]
    return num, cat


def _one_hot() -> OneHotEncoder:
    # Rare categories (< 20 customers) are pooled into one "infrequent" column;
    # categories never seen in training are ignored at scoring time instead of crashing.
    return OneHotEncoder(
        handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False
    )


def build_logreg(num: list[str], cat: list[str]) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                num,
            ),
            ("cat", _one_hot(), cat),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("pre", pre), ("model", LogisticRegression(C=0.1, max_iter=2000))])


def build_lgbm(num: list[str], cat: list[str], **params) -> Pipeline:
    # LightGBM handles missing values natively -> numerics pass through untouched.
    pre = ColumnTransformer(
        [("num", "passthrough", num), ("cat", _one_hot(), cat)],
        verbose_feature_names_out=False,
    )
    defaults = dict(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        verbose=-1,
    )
    model = LGBMClassifier(**{**defaults, **params})
    return Pipeline([("pre", pre), ("model", model)])


def split(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified holdout: train/test keep the same churn rate."""
    return train_test_split(df, test_size=test_size, stratify=df[LABEL], random_state=RANDOM_STATE)


def cross_validate(make_model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """Stratified k-fold; returns one row of metrics per fold."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for i, (tr, va) in enumerate(folds.split(X, y)):
        model = make_model().fit(X.iloc[tr], y.iloc[tr])
        p = model.predict_proba(X.iloc[va])[:, 1]
        rows.append({"fold": i, **classification_metrics(y.iloc[va].to_numpy(), p)})
    return pd.DataFrame(rows)


def summarize_cv(cv: pd.DataFrame) -> dict[str, float]:
    """mean and std per metric, flat dict for mlflow.log_metrics."""
    out = {}
    for col in cv.columns.drop("fold"):
        out[f"cv_{col}_mean"] = float(np.mean(cv[col]))
        out[f"cv_{col}_std"] = float(np.std(cv[col]))
    return out
