# Databricks notebook source
# MAGIC %md
# MAGIC # 03 - Gold: customer feature table (point-in-time)
# MAGIC One row per customer, using only information known **before the snapshot date**
# MAGIC (2016-01-01). The label (churn in Jan-Mar 2016) is stored in a separate table,
# MAGIC because in production labels arrive months after the features.

# COMMAND ----------

import sys
import uuid

sys.path.append("../src")

from pyspark.sql import functions as F

from energy_churn import config
from energy_churn import quality as dq
from energy_churn.delta_io import write_snapshot
from energy_churn.features import churn_labels, customer_features

REF = config.REFERENCE_DATE
client = spark.table(config.table("silver", "client"))
price = spark.table(config.table("silver", "price"))

# COMMAND ----------

features = customer_features(client, price, REF)
labels = churn_labels(client, REF)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quality checks: grain + point-in-time

# COMMAND ----------

T = "gold.customer_features"
n_clients = client.count()
results = [
    dq.check_unique(features, ["id"], T),
    dq.CheckResult(T, "row_count_matches_silver", "error", abs(features.count() - n_clients)),
    dq.check_condition(features, "tenure_non_negative", "tenure_months >= 0", T),
    dq.check_condition(features, "max_12_price_months", "n_price_months <= 12", T),
    dq.check_condition(features, "has_price_history", "n_price_months IS NOT NULL", T, "warn"),
    dq.check_unique(labels, ["id"], "gold.churn_labels"),
]
dq.results_to_df(spark, results, str(uuid.uuid4())).write.mode("append").saveAsTable(
    config.table("ml", "data_quality_log")
)
dq.raise_on_errors(results)

# How many future dates did the point-in-time rule mask? (Documented in the README.)
display(
    client.select(
        F.sum((F.col("date_modif_prod") >= REF).cast("int")).alias("modif_after_snapshot"),
        F.sum((F.col("date_renewal") >= REF).cast("int")).alias("renewal_after_snapshot"),
    )
)

# COMMAND ----------

# One snapshot per reference_date: re-running this month replaces only this month.
for name, df, comment in [
    ("customer_features", features, "Customer features per snapshot (reference_date); no label."),
    ("churn_labels", labels, "Churn within 3 months after reference_date; join on id + date."),
]:
    target = config.table("gold", name)
    write_snapshot(spark, df, target, REF, comment)
    n = spark.table(target).filter(F.col("reference_date") == REF).count()
    print(f"{target} @ {REF}: {n:,} rows, {len(df.columns)} columns")

# COMMAND ----------

# MAGIC %md
# MAGIC ## First look: churn rate by a few features
# MAGIC Joined only here, for a sanity check. Proper EDA is notebook 04.

# COMMAND ----------

gold = spark.table(config.table("gold", "customer_features")).join(
    spark.table(config.table("gold", "churn_labels")), ["id", "reference_date"]
)

display(
    gold.groupBy("channel_sales")
    .agg(F.count("*").alias("customers"), F.round(F.avg("churn"), 3).alias("churn_rate"))
    .orderBy(F.desc("customers"))
)

# COMMAND ----------

display(
    gold.withColumn(
        "price_rise",
        F.when(F.col("price_off_peak_var_change_12m") > 0, "rise").otherwise("no rise"),
    )
    .groupBy("price_rise")
    .agg(F.count("*").alias("customers"), F.round(F.avg("churn"), 3).alias("churn_rate"))
)
