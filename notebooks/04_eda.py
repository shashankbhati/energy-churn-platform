# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - EDA: churn rate, imbalance, first drivers
# MAGIC Short and targeted: what matters for modelling decisions.

# COMMAND ----------

import sys

sys.path.append("../src")

from pyspark.sql import functions as F

from energy_churn import config

gold = spark.table(config.table("gold", "customer_features")).join(
    spark.table(config.table("gold", "churn_labels")), ["id", "reference_date"]
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Imbalance: ~10% churn -> accuracy is useless (predicting "nobody churns" = 90%)

# COMMAND ----------

display(
    gold.groupBy("churn").count().withColumn("share", F.round(F.col("count") / gold.count(), 3))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Churn rate by decile of key features (monotonic pattern = usable signal)

# COMMAND ----------

pdf = gold.toPandas()  # 14.6k rows: fine on the driver. At millions, stay in Spark.

import pandas as pd


def churn_by_decile(col: str) -> pd.DataFrame:
    d = pdf[[col, "churn"]].dropna()
    d["decile"] = pd.qcut(d[col].rank(method="first"), 10, labels=False) + 1
    return (
        d.groupby("decile")
        .agg(low=(col, "min"), high=(col, "max"), churn_rate=("churn", "mean"), n=("churn", "size"))
        .round(3)
    )


for col in ["margin_net_pow_ele", "tenure_months", "months_to_end", "cons_12m", "pow_max"]:
    print(f"\n== {col}")
    print(churn_by_decile(col).to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Categorical drivers

# COMMAND ----------

for col in ["origin_up", "has_gas", "nb_prod_act"]:
    display(
        gold.groupBy(col)
        .agg(F.count("*").alias("customers"), F.round(F.avg("churn"), 3).alias("churn_rate"))
        .orderBy(F.desc("customers"))
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Highly correlated features (matters for logistic regression, less for trees)

# COMMAND ----------

import numpy as np

corr = pdf.select_dtypes("number").drop(columns=["churn"]).corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))  # each pair once
pairs = upper.stack().sort_values(ascending=False)
display(pairs[pairs > 0.9].rename("abs_corr").reset_index())
