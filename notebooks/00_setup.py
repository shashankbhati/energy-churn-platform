# Databricks notebook source
# MAGIC %md
# MAGIC # 00 - Workspace setup
# MAGIC Creates the Unity Catalog schemas (one per medallion layer) and the landing Volume
# MAGIC for raw files. Idempotent: safe to re-run.

# COMMAND ----------

import sys

# Git folder root is on sys.path; our package uses a src/ layout, so add src/.
sys.path.append("../src")

from energy_churn import config

# COMMAND ----------

for layer, schema in config.SCHEMAS.items():
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {config.CATALOG}.{schema}")
    print(f"schema ok: {config.CATALOG}.{schema} ({layer})")

spark.sql(
    f"CREATE VOLUME IF NOT EXISTS "
    f"{config.CATALOG}.{config.SCHEMAS['bronze']}.{config.LANDING_VOLUME}"
)
print("volume ok:", config.landing_path())

# COMMAND ----------

# MAGIC %md
# MAGIC Now upload `client_data.csv` and `price_data.csv` into the Volume
# MAGIC (Catalog Explorer -> workspace -> churn_bronze -> Volumes -> landing -> Upload).
# MAGIC Then re-run the cell below to check.

# COMMAND ----------

files = {f.name: f.size for f in dbutils.fs.ls(config.landing_path())}
for key, name in config.RAW_FILES.items():
    status = f"{files[name] / 1e6:.2f} MB" if name in files else "MISSING"
    print(f"{key:<7} {name:<18} {status}")
