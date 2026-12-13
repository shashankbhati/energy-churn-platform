# Databricks notebook source
# MAGIC %md
# MAGIC # 10 - Retrain a challenger and run the champion/challenger gate
# MAGIC Triggered by drift (or a schedule). Train a new candidate, evaluate champion and
# MAGIC challenger on the **same** held-out data, promote only if the challenger is clearly better.
# MAGIC
# MAGIC Real life: the challenger trains on the newest *labeled* snapshots and both are compared
# MAGIC on the most recent labeled month (out-of-time). Here we have one labeled snapshot, so
# MAGIC the challenger is a retuned model compared on the same untouched holdout.

# COMMAND ----------

# MAGIC %pip install lightgbm shap --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys

sys.path.append("../src")

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from energy_churn import config
from energy_churn.evaluate import (
    best_campaign_depth,
    campaign_profit_table,
    classification_metrics,
    customer_value,
)
from energy_churn.promotion import should_promote
from energy_churn.train import LABEL, build_lgbm, feature_columns, split

mlflow.set_registry_uri("databricks-uc")
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/energy_churn")
MODEL_NAME = config.model_uri_name()
client = MlflowClient()
ECON = config.CAMPAIGN

# COMMAND ----------

# Only labeled snapshots can be used for training (the simulated month has no labels).
df = (
    spark.table(config.table("gold", "customer_features"))
    .join(spark.table(config.table("gold", "churn_labels")), ["id", "reference_date"])
    .toPandas()
)
num, cat = feature_columns(df)
features = num + cat
train, test = split(df)  # same seed as training -> same untouched holdout
y_test = test[LABEL].to_numpy()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Champion on the holdout

# COMMAND ----------

champ_mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
champ_metrics = classification_metrics(y_test, champion.predict_proba(test[features])[:, 1])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Challenger: retrain (here: smaller trees, more of them, stronger regularisation)

# COMMAND ----------

CHALLENGER_PARAMS = dict(
    n_estimators=800, learning_rate=0.02, num_leaves=15, min_child_samples=40, reg_lambda=5.0
)

with mlflow.start_run(run_name="lightgbm_challenger") as run:
    challenger = build_lgbm(num, cat, **CHALLENGER_PARAMS).fit(train[features], train[LABEL])
    score = challenger.predict_proba(test[features])[:, 1]
    chall_metrics = classification_metrics(y_test, score)

    mlflow.log_params({"model": "lightgbm_challenger", **CHALLENGER_PARAMS, **ECON})
    mlflow.log_metrics({f"test_{k}": v for k, v in chall_metrics.items()})
    sample = test[features].head(100)
    info = mlflow.sklearn.log_model(
        challenger, "model", signature=infer_signature(sample, challenger.predict(sample))
    )

display(
    pd.DataFrame({"champion": champ_metrics, "challenger": chall_metrics})
    .round(4)
    .reset_index(names="metric")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## The gate

# COMMAND ----------

profit = campaign_profit_table(
    y_test,
    score,
    customer_value(test["net_margin"], ECON["value_years"]),
    ECON["contact_cost"],
    ECON["offer_cost"],
    ECON["save_rate"],
)
threshold = float(best_campaign_depth(profit)["score_threshold"])

mv = mlflow.register_model(info.model_uri, MODEL_NAME)
client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)

decision = should_promote(champ_metrics, chall_metrics)
tags = {
    "decision_threshold": round(threshold, 6),
    "test_roc_auc": round(chall_metrics["roc_auc"], 4),
    "test_pr_auc": round(chall_metrics["pr_auc"], 4),
    "test_lift_top10": round(chall_metrics["lift_top10"], 3),
    "reference_date": config.REFERENCE_DATE,
    "gate_vs_version": champ_mv.version,
    "gate_decision": "promoted" if decision.promote else "rejected",
    "gate_reason": decision.reason,
}
for k, v in tags.items():
    client.set_model_version_tag(MODEL_NAME, mv.version, k, str(v))

if decision.promote:
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    print(f"PROMOTED v{mv.version} to @champion (was v{champ_mv.version}): {decision.reason}")
else:
    print(f"KEPT v{champ_mv.version} as @champion; v{mv.version} rejected: {decision.reason}")
print("Rollback at any time = move the @champion alias back to an older version.")
