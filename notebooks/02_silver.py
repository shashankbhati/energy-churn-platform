# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - Silver: typed, cleaned, quality-checked
# MAGIC Bronze (all strings) -> sentinels to null -> explicit types -> dedup -> quality checks.
# MAGIC **Blocking checks fail before anything is written**, so silver never holds bad data.

# COMMAND ----------

import sys
import uuid

sys.path.append("../src")

from energy_churn import config
from energy_churn import quality as dq
from energy_churn.silver import (
    CLIENT_SCHEMA,
    CLIENT_SENTINEL_COLS,
    PRICE_SCHEMA,
    cast_columns,
    deduplicate,
    replace_sentinels,
)

run_id = str(uuid.uuid4())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Client table

# COMMAND ----------

client_raw = spark.table(config.table("bronze", "client"))

client = (
    client_raw.transform(lambda d: replace_sentinels(d, CLIENT_SENTINEL_COLS))
    .transform(lambda d: cast_columns(d, CLIENT_SCHEMA))
    .transform(lambda d: deduplicate(d, ["id"], "_ingested_at"))
)

T = "silver.client"
results = [
    dq.check_unique(client, ["id"], T),
    *dq.check_not_null(client, ["id", "churn", "date_activ", "date_end"], T),
    dq.check_condition(client, "churn_binary", "churn IN (0, 1)", T),
    dq.check_condition(
        client, "consumption_non_negative", "cons_12m >= 0 AND cons_gas_12m >= 0", T
    ),
    dq.check_condition(client, "activation_before_end", "date_activ <= date_end", T),
    dq.check_condition(client, "has_gas_known", "has_gas IS NOT NULL", T, severity="warn"),
    # Compare against the sentinel-cleaned (not yet cast) data, so only real cast failures count.
    *dq.check_cast_failures(
        replace_sentinels(client_raw, CLIENT_SENTINEL_COLS), client, list(CLIENT_SCHEMA), T
    ),
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Price table (one row per customer per month)

# COMMAND ----------

price_raw = spark.table(config.table("bronze", "price"))

price = cast_columns(price_raw, PRICE_SCHEMA).transform(
    lambda d: deduplicate(d, ["id", "price_date"], "_ingested_at")
)

T = "silver.price"
price_cols = [c for c in PRICE_SCHEMA if c != "price_date"]
results += [
    dq.check_unique(price, ["id", "price_date"], T),
    *dq.check_not_null(price, ["id", "price_date"], T),
    dq.check_condition(
        price, "prices_non_negative", " AND ".join(f"{c} >= 0" for c in price_cols), T
    ),
    *dq.check_cast_failures(price_raw, price, list(PRICE_SCHEMA), T),
]

# Referential integrity: every client should have price history (warn, don't block).
clients_without_prices = client.join(price.select("id").distinct(), "id", "left_anti").count()
results.append(dq.CheckResult("silver.client", "has_price_history", "warn", clients_without_prices))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log all results, then block on errors

# COMMAND ----------

results_df = dq.results_to_df(spark, results, run_id)
results_df.write.mode("append").saveAsTable(config.table("ml", "data_quality_log"))
display(results_df.orderBy("passed", "severity"))

dq.raise_on_errors(results)  # stops the notebook (and the Job) here if anything blocking failed

# COMMAND ----------

for name, df in [("client", client), ("price", price)]:
    target = config.table("silver", name)
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(target)
    print(f"{target}: {spark.table(target).count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Delta schema enforcement
# MAGIC Appending a row with the wrong type is rejected, so a broken upstream file can't
# MAGIC silently corrupt the table. (Schema *evolution* would need an explicit `mergeSchema`.)

# COMMAND ----------

bad = spark.createDataFrame([("x", "not_a_date")], "id string, price_date string")
try:
    bad.write.mode("append").saveAsTable(config.table("silver", "price"))
except Exception as e:
    print("Rejected as expected:", type(e).__name__, str(e)[:200])

# COMMAND ----------

display(spark.table(config.table("silver", "client")).limit(5))
