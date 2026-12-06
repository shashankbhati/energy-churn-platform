# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Bronze: raw CSV -> Delta
# MAGIC Land each raw file as a Delta table **as delivered**: all columns as strings,
# MAGIC plus lineage columns (`_ingested_at`, `_source_file`). No cleaning here.

# COMMAND ----------

import sys

sys.path.append("../src")

from energy_churn import config
from energy_churn.ingest import read_raw_csv, standardize_column_names, with_ingestion_metadata

# COMMAND ----------

for key, filename in config.RAW_FILES.items():
    path = config.landing_path(filename)
    target = config.table("bronze", key)

    df = (
        read_raw_csv(spark, path)
        .transform(standardize_column_names)
        .transform(lambda d, p=path: with_ingestion_metadata(d, p))
    )

    # Overwrite = idempotent re-runs for a one-off snapshot.
    # With monthly deliveries you'd append instead and keep every delivery.
    (
        df.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(target)
    )
    print(f"{target}: {spark.table(target).count():,} rows, {len(df.columns)} columns")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Inspect what landed
# MAGIC Paste the output of the next cell back to Claude: the exact column list drives silver.

# COMMAND ----------

for key in config.RAW_FILES:
    t = config.table("bronze", key)
    print(f"\n== {t}")
    print(spark.table(t).columns)

display(spark.table(config.table("bronze", "client")).limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Delta Lake: every write is a version (time travel)

# COMMAND ----------

display(spark.sql(f"DESCRIBE HISTORY {config.table('bronze', 'client')}"))

# COMMAND ----------

# Read the table as it was at version 0 (useful for audits and debugging).
spark.read.option("versionAsOf", 0).table(config.table("bronze", "client")).count()
