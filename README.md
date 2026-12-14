# Energy Customer Churn & Pricing Platform

[![CI](https://github.com/shashankbhati/energy-churn-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/shashankbhati/energy-churn-platform/actions/workflows/ci.yml)

An end-to-end churn ML system for an energy supplier on **Databricks**. It runs from raw files to a monthly scoring job with drift monitoring and a champion/challenger gate.

**Stack:** PySpark · Delta Lake · Unity Catalog · MLflow (tracking + UC model registry) · LightGBM · SHAP · Databricks Jobs · pytest · GitHub Actions

---

## Business problem

An energy supplier loses customers to competitors. They often leave around the end of a contract, or after a price-increase letter, which in Germany triggers a special cancellation right (*Sonderkündigungsrecht*). Retention offers cost money, so the business needs to know:

1. **Who** is likely to churn in the next 3 months?
2. **Why?** The top drivers for each customer, for the call agent.
3. **Who is worth contacting**, given contact cost, offer cost and customer margin?
4. **When is the model out of date?** Has the customer base changed since training?

## Architecture

```mermaid
flowchart LR
    CSV[Raw CSVs] --> VOL[(UC Volume<br/>landing)]
    VOL -->|01 ingest| BRZ[Bronze<br/>raw, all strings<br/>+ lineage cols]
    BRZ -->|02 types, nulls,<br/>dedup, DQ checks| SLV[Silver<br/>clean & typed]
    SLV -->|03 point-in-time<br/>features| GLD[Gold<br/>customer_features<br/>per snapshot]
    SLV --> LBL[Gold<br/>churn_labels]
    GLD --> TRN[05 Train<br/>LogReg vs LightGBM<br/>CV, SHAP, profit]
    LBL --> TRN
    TRN -->|log + register| REG[(MLflow UC registry<br/>churn_model@champion)]

    subgraph JOB [Monthly Databricks Job]
        SCR[07 Batch scoring] --> MON[08 Monitoring<br/>PSI drift]
    end
    GLD --> SCR
    REG -->|load by alias| SCR
    SCR --> SCO[(churn_scores<br/>+ top reasons)] --> CRM[CRM contact list]
    MON --> PSI[(monitoring_psi)]
    MON -->|drift alert| RET[10 Retrain challenger<br/>champion/challenger gate]
    RET -->|promote only if better| REG
    SLV -.-> DQ[(data_quality_log)]
```

| Layer | Unity Catalog object | Purpose |
|---|---|---|
| Landing | `churn_bronze.landing` (Volume) | Raw files as delivered |
| Bronze | `churn_bronze.client`, `.price` | Exact copy, all strings, plus `_ingested_at` and `_source_file`. Replayable. |
| Silver | `churn_silver.client`, `.price` | Explicit types, `"MISSING"` → null, deduplicated, **blocking quality checks** |
| Gold | `churn_gold.customer_features`, `.churn_labels` | One row per customer **per snapshot date**. Labels are kept separate, because they arrive later. |
| ML | `churn_ml.churn_model`, `.churn_scores`, `.monitoring_psi`, `.data_quality_log`, `.crm_contact_list` | Model registry, outputs and observability |

**Design choices:**
- **Logic lives in a tested package; notebooks are thin.** `src/energy_churn/` is shared by training *and* scoring, so features are computed the same way both times, which prevents training-serving skew. 54 unit tests run on local Spark in **ANSI mode**, the same as Databricks serverless.
- **Quality gates before writes.** Blocking checks stop the pipeline *before* bad data reaches silver or gold. Every result is logged to `data_quality_log`.
- **Point-in-time features.** Only information dated before the snapshot (2016-01-01) is used. See [Data leakage](#data-leakage).
- **Snapshots, not overwrites.** Gold and scores are written per `reference_date` with Delta `replaceWhere`. Re-running a month is idempotent, and history is kept for monitoring.
- **The model is loaded by alias, never by path.** Promotion and rollback mean moving `@champion`. The decision threshold is stored as a tag on the model version, so it always matches the model in use.

## Dataset

BCG "PowerCo" SME churn dataset from Kaggle: 14,606 customers of a European electricity and gas supplier (`client_data.csv`), plus 193,002 monthly 2015 prices (`price_data.csv`). The label is *churned within 3 months after the snapshot*. Churn rate: **9.7%**.

**Honest limits:**
- It's a single snapshot, so true out-of-time validation isn't possible.
- The customers are SMEs, not households.
- The data is from 2015.
- Some fields are hashed for privacy.

No supplier publishes its customer data, so this is the closest real energy churn dataset. Raw data isn't committed to this repo.

## Results

Stratified 80/20 holdout plus stratified 5-fold CV on the training part.

| Model | CV ROC-AUC | Holdout ROC-AUC | PR-AUC (base rate 0.097) | Precision in top 10% | **Lift in top 10%** |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.649 ± 0.015 | 0.646 | 0.174 | 22.6% | 2.3× |
| **LightGBM (champion)** | **0.698 ± 0.031** | **0.718** | **0.363** | **34.9%** | **3.6×** |

- **Threshold from business value, not 0.5.** Assumptions: contact cost €5, offer €20, 30% of reached churners saved, a saved customer worth 2 years of net margin. Expected profit peaks when contacting the **top ~10%** (about €8k on 2,922 holdout customers). Contacting everyone **loses** about €35k.
- **Top drivers (SHAP):** margins on the power subscription, subscribed power, months since the last renewal, the acquisition campaign (`origin_up`), net margin, tenure. Each scored customer gets their **top 3 reasons** for the CRM.
- **Calibration:** close to the diagonal, with slight over-prediction in the highest decile.

## Data leakage

The churn window is Jan–Mar 2016. **67 product-modification dates and 1,006 renewal dates fall inside that window**. A product change in January may well be a retention action on a customer who had already decided to leave. Using those dates would inflate test scores and then fail in production, so any date on or after the snapshot is masked, and prices are filtered to before the snapshot. Unit tests include planted "future" values that must be ignored.

## Monitoring: a simulated production month

`09_simulate_next_month` creates a synthetic February snapshot. Everyone is one month older, and **40% of customers receive a +12% price-increase letter**. Running the monthly job on it shows:

- **7 features with significant drift** (PSI > 0.25), led by price change (0.73), largest monthly price jump (0.74) and the 3-month average price (0.30). Ageing features (`months_since_renewal`, `months_to_end`) drift too: that's expected and harmless. PSI raises the flag; a person interprets it.
- **The churn scores barely move** (score PSI 0.009). The model learned from a year in which only 4% of customers had a price rise, so it **can't predict how customers react to an increase**. That's the core argument for retraining on post-increase labels and for testing pricing decisions with A/B holdouts.
- **Performance needs labels**, which arrive about 3 months later (delayed labels). Until then, input and score drift are the early-warning signals.
- **Champion/challenger gate:** a retuned challenger had slightly higher ROC-AUC but lower PR-AUC (0.345 vs 0.363), so it was **rejected**, and the champion stayed. The decision and reason are stored as model-version tags.

## Repo structure

```
notebooks/          thin Databricks notebooks (source .py format), run in order 00 → 10
  00_setup  01_bronze  02_silver  03_gold_features  04_eda  05_train_churn
  07_batch_scoring  08_monitoring  09_simulate_next_month  10_retrain_challenger
src/energy_churn/   ingest, silver, quality, features, train, evaluate, explain,
                    scoring, monitoring, promotion, simulate, delta_io, config
tests/              54 pytest unit tests (local Spark, ANSI mode)
docs/               databricks_setup, model_card, sas_migration
sas_example/        SAS churn model and its PySpark + sklearn translation
.github/workflows/  CI: ruff + pytest on every push
```

## Running it

**Databricks Free Edition:** see [docs/databricks_setup.md](docs/databricks_setup.md). Run notebooks `00`–`05` once, then the monthly job (`07` → `08`) with a `reference_date` job parameter.

**Locally** (Python 3.11 and Java 17 for PySpark):
```bash
uv venv --python 3.11 && uv pip install -e ".[dev]"
pre-commit install
pytest
```

## Databricks Free Edition notes

| Topic | What I did |
|---|---|
| Serverless compute only | No cluster configuration. Libraries via `%pip` in notebooks. No RDD / `sparkContext` APIs. |
| ANSI SQL mode on by default | `try_cast` / `try_divide` in transformations; local tests run with ANSI on as well |
| Model registry | Unity Catalog registry with aliases (`@champion`, `@challenger`) instead of the legacy stages |
| Jobs | A monthly job of two notebook tasks (`score` → `monitor`) passing a `reference_date` parameter. `drift_alert` is published as a task value for an optional If/else retraining branch. |

## What I'd do differently in production

- **Out-of-time validation:** train on older snapshots, validate on the latest labeled month. Monitor realised lift once labels arrive.
- **Uplift modelling with A/B holdouts:** the churn model predicts *who will leave*, not *who can be saved*. Keep a random holdout in every campaign to measure the true effect, then target persuadable customers rather than "sure things" and "lost causes".
- **Feature store and scale:** a Databricks Feature Store / UC feature tables, PSI computed in Spark (`approxQuantile`) instead of pandas.
- **Azure deployment:** ADLS Gen2, Data Factory, Key Vault, service principals, dev/prod workspaces deployed with Asset Bundles. See [docs/azure_architecture.md](docs/azure_architecture.md).
- **Fairness and governance:** check score distributions across customer groups. Document the model in a model card ([docs/model_card.md](docs/model_card.md)). Get human sign-off on promotion.
- **Migration from SAS:** replicate first, run in parallel, compare scores, then improve. See [docs/sas_migration.md](docs/sas_migration.md).
