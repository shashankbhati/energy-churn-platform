# Databricks notebook source
# MAGIC %md
# MAGIC # 08 - Monitoring (runs after scoring in the monthly Job)
# MAGIC Compares this month with the **training snapshot** (the baseline the model learned from):
# MAGIC 1. **Data drift**: PSI per feature (inputs changed?) - visible immediately
# MAGIC 2. **Score drift**: PSI of the churn score + change in contact volume
# MAGIC 3. **Performance**: only once labels exist (3 months later) - "delayed labels"
# MAGIC 4. **Decision**: drift alert -> the Job can trigger retraining (notebook 10)

# COMMAND ----------

import contextlib
import sys

sys.path.append("../src")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from sklearn.metrics import roc_auc_score

from energy_churn import config
from energy_churn.delta_io import write_snapshot
from energy_churn.evaluate import lift_at
from energy_churn.features import CATEGORICAL_COLS
from energy_churn.monitoring import PSI_MODERATE, PSI_SIGNIFICANT, psi, psi_report, psi_status

dbutils.widgets.text("reference_date", config.REFERENCE_DATE)
dbutils.widgets.text("baseline_date", config.REFERENCE_DATE)
REF = dbutils.widgets.get("reference_date")
BASE = dbutils.widgets.get("baseline_date")


def snapshot(table: str, date: str):
    return spark.table(config.table(*table.split("."))).filter(F.col("reference_date") == date)


# COMMAND ----------

baseline = snapshot("gold.customer_features", BASE).toPandas()
current = snapshot("gold.customer_features", REF).toPandas()
cat = [c for c in CATEGORICAL_COLS if c in current.columns]
num = [
    c for c in current.select_dtypes("number").columns if c not in {"id", "reference_date", *cat}
]
print(f"baseline {BASE}: {len(baseline):,} | current {REF}: {len(current):,} customers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Data drift: PSI per feature

# COMMAND ----------

report = psi_report(baseline, current, num, cat)
display(report.round(4).head(20))

top = report.head(15)[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top.feature, top.psi, color=np.where(top.psi >= PSI_SIGNIFICANT, "crimson", "steelblue"))
ax.axvline(PSI_MODERATE, ls="--", color="orange", label="moderate (0.10)")
ax.axvline(PSI_SIGNIFICANT, ls="--", color="crimson", label="significant (0.25)")
ax.set_xlabel("PSI vs training snapshot")
ax.set_title(f"Feature drift {REF} vs {BASE}")
ax.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Score drift: is the model suddenly seeing many more 'risky' customers?

# COMMAND ----------

s_base = snapshot("ml.churn_scores", BASE).toPandas()
s_cur = snapshot("ml.churn_scores", REF).toPandas()
score_psi = psi(s_base["churn_score"], s_cur["churn_score"])
print(
    f"score PSI {score_psi:.3f} ({psi_status(score_psi)}) | mean score "
    f"{s_base.churn_score.mean():.3f} -> {s_cur.churn_score.mean():.3f} | contacts "
    f"{int(s_base.contact.sum()):,} -> {int(s_cur.contact.sum()):,}"
)

fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0, max(s_base.churn_score.max(), s_cur.churn_score.max()), 40)
ax.hist(s_base.churn_score, bins, alpha=0.5, density=True, label=f"baseline {BASE}")
ax.hist(s_cur.churn_score, bins, alpha=0.5, density=True, label=f"current {REF}")
ax.set_xlabel("churn score")
ax.legend()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Performance: only possible once labels have arrived
# MAGIC Churn is observed 3 months after the snapshot. Until then we can only watch inputs and
# MAGIC scores (proxy signals). When labels arrive, compare realised AUC / lift with training.

# COMMAND ----------

labeled = s_cur.merge(snapshot("gold.churn_labels", REF).toPandas(), on=["id", "reference_date"])
if labeled.empty:
    realised_auc = realised_lift = None
    print(f"No labels yet for {REF}: performance check due ~3 months after the snapshot.")
else:
    realised_auc = roc_auc_score(labeled.churn, labeled.churn_score)
    realised_lift = lift_at(labeled.churn.to_numpy(), labeled.churn_score.to_numpy(), 0.1)
    print(f"Realised on {len(labeled):,} labeled customers: AUC {realised_auc:.3f}, "
          f"lift@10% {realised_lift:.2f}")  # fmt: skip
    # NB: for the training snapshot this is (mostly) in-sample, so optimistic.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Log results + decide

# COMMAND ----------

significant = report.loc[report.status == "significant", "feature"].tolist()
drift_alert = bool(significant) or score_psi >= PSI_SIGNIFICANT

score_row = pd.DataFrame(
    [{"feature": "__churn_score__", "psi": score_psi, "status": psi_status(score_psi),
      "missing_baseline": 0.0, "missing_current": 0.0}]
)  # fmt: skip
results = spark.createDataFrame(
    pd.concat([report, score_row], ignore_index=True).assign(baseline_date=BASE, reference_date=REF)
).withColumns(
    {
        "reference_date": F.to_date("reference_date"),
        "baseline_date": F.to_date("baseline_date"),
        "checked_at": F.current_timestamp(),
    }
)
write_snapshot(
    spark,
    results,
    config.table("ml", "monitoring_psi"),
    REF,
    "PSI per feature and for the churn score, per snapshot vs the training baseline.",
)

# Lets a Job's If/else task decide whether to run retraining (no-op when interactive).
with contextlib.suppress(Exception):
    dbutils.jobs.taskValues.set(key="drift_alert", value=drift_alert)

print(
    f"DRIFT ALERT: {len(significant)} significant feature(s) {significant[:5]} "
    "-> retraining recommended (notebook 10)"
    if drift_alert
    else "No significant drift: keep the champion."
)
