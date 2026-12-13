# Databricks notebook source
# MAGIC %md
# MAGIC # 07 - Batch scoring (runs monthly as a Databricks Job)
# MAGIC Load whatever model currently holds the `@champion` alias, score every customer of
# MAGIC one snapshot, write scores + top reasons to `churn_ml.churn_scores`, refresh the
# MAGIC CRM contact list. Parameter: `reference_date` (the job passes it in).

# COMMAND ----------

# MAGIC %pip install lightgbm shap --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys

sys.path.append("../src")

import mlflow
from mlflow.tracking import MlflowClient
from pyspark.sql import functions as F

from energy_churn import config
from energy_churn.delta_io import write_snapshot
from energy_churn.monitoring import schema_check
from energy_churn.scoring import score_customers

dbutils.widgets.text("reference_date", config.REFERENCE_DATE)
REF = dbutils.widgets.get("reference_date")
MODEL_NAME = config.model_uri_name()
mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the champion: by alias, never by version number or file path
# MAGIC Promoting or rolling back a model = moving the alias. This notebook never changes.

# COMMAND ----------

mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
threshold = float(mv.tags["decision_threshold"])
feature_cols = list(model.feature_names_in_)  # exactly the columns it was trained on
print(f"{MODEL_NAME} v{mv.version} | threshold {threshold:.3f} | {len(feature_cols)} features")

# COMMAND ----------

features = (
    spark.table(config.table("gold", "customer_features"))
    .filter(F.col("reference_date") == REF)
    .toPandas()
)
if features.empty:
    raise ValueError(f"No gold snapshot for reference_date={REF}")

# Fail loudly if the gold table no longer has what the model expects.
schema = schema_check(feature_cols, list(features.columns))
if schema["missing"]:
    raise ValueError(f"Gold snapshot is missing model features: {schema['missing']}")
print(f"{len(features):,} customers to score for {REF}")

# COMMAND ----------

scores = score_customers(model, features, feature_cols, threshold, mv.version)

scores_sdf = (
    spark.createDataFrame(scores)
    .withColumn("reference_date", F.to_date("reference_date"))
    .withColumn("scored_at", F.current_timestamp())
)
write_snapshot(
    spark,
    scores_sdf,
    config.table("ml", "churn_scores"),
    REF,
    "Monthly churn scores per customer, with contact flag and SHAP top reasons.",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Hand-over to the CRM
# MAGIC In a real setup the CRM / campaign tool reads this view (or an export job pushes it).
# MAGIC Only what the call centre needs: who, how risky, and why.

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE VIEW {config.table("ml", "crm_contact_list")} AS
SELECT id, reference_date, ROUND(churn_score, 3) AS churn_score, risk_decile, top_reasons,
       model_version
FROM {config.table("ml", "churn_scores")}
WHERE contact
  AND reference_date = (SELECT MAX(reference_date) FROM {config.table("ml", "churn_scores")})
ORDER BY churn_score DESC
""")

n_contact = int(scores["contact"].sum())
print(
    f"{REF}: {len(scores):,} scored | {n_contact:,} to contact "
    f"({n_contact / len(scores):.1%}) | mean score {scores['churn_score'].mean():.3f}"
)
display(spark.table(config.table("ml", "crm_contact_list")).limit(20))
