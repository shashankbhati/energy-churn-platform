# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Train churn model, track in MLflow, register champion
# MAGIC 1. Baseline (logistic regression) vs LightGBM, stratified 5-fold CV + holdout
# MAGIC 2. Ranking metrics for imbalanced data: ROC-AUC, PR-AUC, lift, calibration
# MAGIC 3. Threshold from campaign economics, not from 0.5
# MAGIC 4. SHAP: global drivers + per-customer reasons
# MAGIC 5. Register best model in Unity Catalog as `churn_model`, alias `@champion`

# COMMAND ----------

# MAGIC %pip install lightgbm shap --quiet

# COMMAND ----------

dbutils.library.restartPython()  # pick up the freshly installed packages

# COMMAND ----------

import sys

sys.path.append("../src")

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from energy_churn import config
from energy_churn.evaluate import (
    calibration_table,
    campaign_profit_table,
    classification_metrics,
    lift_table,
)
from energy_churn.explain import global_importance, shap_values, top_reasons
from energy_churn.train import (
    LABEL,
    build_lgbm,
    build_logreg,
    cross_validate,
    feature_columns,
    split,
    summarize_cv,
)

mlflow.set_registry_uri("databricks-uc")  # models live in Unity Catalog
user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_experiment(f"/Users/{user}/energy_churn")
MODEL_NAME = config.model_uri_name()  # workspace.churn_ml.churn_model

# COMMAND ----------

# MAGIC %md
# MAGIC ## Data: features joined with labels (only here, at training time)

# COMMAND ----------

df = (
    spark.table(config.table("gold", "customer_features"))
    .join(spark.table(config.table("gold", "churn_labels")), ["id", "reference_date"])
    .toPandas()
)
num, cat = feature_columns(df)
features = num + cat
train, test = split(df)
print(f"train {len(train):,} | test {len(test):,} | churn rate {df[LABEL].mean():.3f}")
print(f"{len(num)} numeric + {len(cat)} categorical features")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Campaign economics (assumptions, agree these with the business)

# COMMAND ----------

ECON = {
    "contact_cost": 5.0,  # EUR per contact (call centre / outbound mix)
    "offer_cost": 20.0,  # EUR retention discount per contacted customer
    "save_rate": 0.30,  # share of contacted churners who stay thanks to the offer
    "value_years": 2,  # a saved customer is worth this many years of net margin
}


def customer_value(frame: pd.DataFrame) -> pd.Series:
    return frame["net_margin"].clip(lower=0).fillna(0) * ECON["value_years"]


# COMMAND ----------

# MAGIC %md
# MAGIC ## Train + evaluate both models, one MLflow run each

# COMMAND ----------

MODELS = {
    "logreg_baseline": lambda: build_logreg(num, cat),
    "lightgbm": lambda: build_lgbm(num, cat),
}
results = {}

for name, make_model in MODELS.items():
    with mlflow.start_run(run_name=name) as run:
        cv = cross_validate(make_model, train[features], train[LABEL])
        model = make_model().fit(train[features], train[LABEL])
        score = model.predict_proba(test[features])[:, 1]
        test_metrics = classification_metrics(test[LABEL].to_numpy(), score)

        mlflow.log_params(
            {"model": name, "n_features": len(features), "train_rows": len(train), **ECON}
        )
        model_params = model.named_steps["model"].get_params().items()
        mlflow.log_params(
            {f"m_{k}": v for k, v in model_params if isinstance(v, int | float | str)}
        )
        mlflow.log_metrics(summarize_cv(cv))
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

        profit = campaign_profit_table(
            test[LABEL].to_numpy(),
            score,
            customer_value(test).to_numpy(),
            ECON["contact_cost"],
            ECON["offer_cost"],
            ECON["save_rate"],
        )
        best = profit.loc[profit["profit"].idxmax()]
        mlflow.log_metrics({"best_profit_test": best["profit"], "best_depth": best["depth"]})
        mlflow.log_table(lift_table(test[LABEL].to_numpy(), score), "lift_table.json")
        mlflow.log_table(profit, "profit_table.json")

        signature = infer_signature(
            test[features].head(100), model.predict(test[features].head(100))
        )
        # Keep the returned URI: works for MLflow 2 (runs:/...) and MLflow 3 (models:/...).
        model_info = mlflow.sklearn.log_model(
            model, "model", signature=signature, input_example=test[features].head(3)
        )
        results[name] = {
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "model": model,
            "score": score,
            "profit": profit,
            **test_metrics,
            "cv_roc_auc": summarize_cv(cv)["cv_roc_auc_mean"],
        }

comparison = pd.DataFrame(
    {n: {k: v for k, v in r.items() if isinstance(v, float)} for n, r in results.items()}
).T.round(3)
display(comparison.reset_index(names="model"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Lift: how many times more churners in each score decile than at random

# COMMAND ----------

best_name = max(results, key=lambda n: results[n]["pr_auc"])
best_res = results[best_name]
y_test = test[LABEL].to_numpy()
print("Best model:", best_name)
display(lift_table(y_test, best_res["score"]).round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Calibration: does a predicted 30% mean 30%?

# COMMAND ----------

cal = calibration_table(y_test, best_res["score"])
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, cal.predicted.max()], [0, cal.predicted.max()], "--", color="grey", label="perfect")
ax.plot(cal.predicted, cal.observed, "o-", label=best_name)
ax.set_xlabel("predicted churn probability")
ax.set_ylabel("observed churn rate")
ax.legend()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Threshold from business value
# MAGIC Contact the top X% by score. Each contact costs money; only real churners we save
# MAGIC bring value back. Profit peaks where the marginal contact stops paying for itself.

# COMMAND ----------

profit = best_res["profit"]
display(profit.round(3))

best_row = profit.loc[profit["profit"].idxmax()]
DECISION_THRESHOLD = float(best_row["score_threshold"])
print(
    f"Contact top {best_row['depth']:.0%} (score >= {DECISION_THRESHOLD:.3f}): "
    f"precision {best_row['precision']:.0%}, reaches {best_row['recall']:.0%} of churners, "
    f"expected profit {best_row['profit']:,.0f} EUR on {len(test):,} test customers"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## SHAP: what drives churn risk (global) and why for one customer

# COMMAND ----------

lgbm = results["lightgbm"]["model"]
sv = shap_values(lgbm, test[features])
imp = global_importance(sv, top=15)

fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(imp.feature[::-1], imp.mean_abs_shap[::-1])
ax.set_xlabel("mean |SHAP| (impact on churn log-odds)")
ax.set_title("Top churn drivers")
plt.tight_layout()
plt.show()

with mlflow.start_run(run_id=results["lightgbm"]["run_id"]):
    mlflow.log_figure(fig, "shap_global_importance.png")
    mlflow.log_table(imp, "shap_global_importance.json")

# COMMAND ----------

reasons = top_reasons(sv, k=3)
at_risk = test.assign(churn_score=results["lightgbm"]["score"], top_reasons=reasons)
display(
    at_risk.sort_values("churn_score", ascending=False)[
        ["id", "churn_score", "top_reasons", LABEL]
    ].head(10)
)

# COMMAND ----------

# Per-customer view: the highest-risk customer, feature by feature.
top_id = at_risk.sort_values("churn_score", ascending=False).index[0]
print(sv.loc[top_id].sort_values(key=abs, ascending=False).head(8).round(3).to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register the best model in Unity Catalog, alias `@champion`
# MAGIC The decision threshold travels with the model version (as a tag), so the
# MAGIC scoring job always uses the threshold that belongs to the model it loads.

# COMMAND ----------

mv = mlflow.register_model(best_res["model_uri"], MODEL_NAME)
client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
for k, v in {
    "decision_threshold": round(DECISION_THRESHOLD, 6),
    "test_roc_auc": round(best_res["roc_auc"], 4),
    "test_pr_auc": round(best_res["pr_auc"], 4),
    "test_lift_top10": round(best_res["lift_top10"], 3),
    "reference_date": config.REFERENCE_DATE,
}.items():
    client.set_model_version_tag(MODEL_NAME, mv.version, k, str(v))

print(f"Registered {MODEL_NAME} v{mv.version} as @champion ({best_name})")
