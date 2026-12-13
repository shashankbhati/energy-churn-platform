"""Translation of churn_model.sas to PySpark + scikit-learn.

Goal of the first migration step: REPLICATE the SAS model (same features, same
semantics, same scores) before improving anything. Each SAS quirk that changes numbers
is reproduced explicitly and commented, so parallel-run differences can be explained.
"""

import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REF_DATE = "2016-01-01"
NUMERIC = [
    "tenure_months",
    "months_to_end",
    "has_gas_flag",
    "cons_12m",
    "cons_ratio",
    "margin_net_pow_ele",
    "net_margin",
    "pow_max",
]


def intck_month(start, end):
    """SAS intck('month', start, end): month BOUNDARIES crossed.

    intck('month', '31JAN2015'd, '01FEB2015'd) = 1, while floor(months_between) = 0.
    Using Spark's months_between here would silently change tenure for many customers.
    """
    return (F.year(end) * 12 + F.month(end)) - (F.year(start) * 12 + F.month(start))


def data_step(client_raw: DataFrame) -> DataFrame:
    """DATA step mart.client_clean + PROC SORT NODUPKEY."""
    ref = F.to_date(F.lit(REF_DATE))
    activ = F.to_date("date_activ")
    dend = F.to_date("date_end")
    cons_12m = F.col("cons_12m").cast("double")
    return (
        client_raw.select(
            "id",
            F.col("churn").cast("int").alias("churn"),
            intck_month(activ, ref).alias("tenure_months"),
            intck_month(ref, dend).alias("months_to_end"),
            (F.col("has_gas") == "t").cast("int").alias("has_gas_flag"),
            cons_12m.alias("cons_12m"),
            # SAS: only computed if cons_12m > 0, otherwise missing (.)
            F.when(cons_12m > 0, F.col("cons_last_month") / (cons_12m / 12)).alias("cons_ratio"),
            *[
                F.col(c).cast("double").alias(c)
                for c in ["margin_net_pow_ele", "net_margin", "pow_max"]
            ],
            F.when(F.col("channel_sales") == "MISSING", "unknown")
            .otherwise(F.col("channel_sales"))
            .alias("channel_sales"),
        )
        # NODUPKEY keeps the FIRST row per key in sort order; make the order explicit.
        .dropDuplicates(["id"])
    )


def proc_logistic(train: pd.DataFrame) -> Pipeline:
    """PROC LOGISTIC: unpenalised MLE, reference coding, listwise deletion of missing rows."""
    complete = train.dropna(subset=NUMERIC + ["channel_sales"])  # SAS drops these silently
    pre = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            # param=ref ref='unknown' -> drop the reference level
            ("cat", OneHotEncoder(drop=["unknown"], handle_unknown="ignore"), ["channel_sales"]),
        ]
    )
    # sklearn's default is L2-penalised (C=1.0); SAS fits plain maximum likelihood.
    model = LogisticRegression(penalty=None, max_iter=5000)
    return Pipeline([("pre", pre), ("model", model)]).fit(
        complete[NUMERIC + ["channel_sales"]], complete["churn"]
    )


def compare_with_sas(sas_scores: pd.DataFrame, new_scores: pd.DataFrame) -> pd.Series:
    """Parallel run: per-customer difference between SAS P_1 and the new probability."""
    m = sas_scores[["id", "P_1"]].merge(new_scores[["id", "churn_score"]], on="id")
    return (m["P_1"] - m["churn_score"]).abs().describe()
