# Databricks notebook source
# MAGIC %md
# MAGIC # 09 - Simulate next month (February 2016)
# MAGIC We only have one real snapshot. To experience a month in production, create a
# MAGIC **synthetic** February snapshot: everyone one month older, and 40% of customers got a
# MAGIC **price-increase letter (+12%)**. Then run 07 (scoring) and 08 (monitoring) with
# MAGIC `reference_date = 2016-02-01` and watch the drift being detected.
# MAGIC
# MAGIC Synthetic data: never used for training, and it has no labels.

# COMMAND ----------

import sys

sys.path.append("../src")

from pyspark.sql import functions as F

from energy_churn import config
from energy_churn.delta_io import align_to_schema, write_snapshot
from energy_churn.simulate import simulate_next_month

TABLE = config.table("gold", "customer_features")
NEXT = config.SIMULATED_NEXT_DATE

# COMMAND ----------

jan = spark.table(TABLE).filter(F.col("reference_date") == config.REFERENCE_DATE)
feb = simulate_next_month(jan.toPandas(), price_increase=0.12, share_affected=0.4)
print(f"price letter sent to {feb.simulated_price_letter.mean():.0%} of customers")

# COMMAND ----------

# Back to Spark with EXACTLY the gold schema: pandas turned int columns with missing values
# into floats with NaN, which Delta schema enforcement (and ANSI casts) would reject.
feb_sdf = align_to_schema(
    spark.createDataFrame(feb.drop(columns=["simulated_price_letter"])), jan.schema
)
write_snapshot(spark, feb_sdf, TABLE, NEXT)

display(spark.table(TABLE).groupBy("reference_date").count().orderBy("reference_date"))
