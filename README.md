# Energy Customer Churn & Pricing Platform

End-to-end churn & pricing ML system for an energy supplier, built on **Databricks (PySpark, Delta Lake, MLflow, Jobs)** with CI on **GitHub Actions**.

> Status: 🚧 work in progress — Phase 0 (setup) done.

## Business problem

An energy supplier loses SME customers to competitors, often around contract/bonus end (~12 months) or after a price-increase letter (which triggers a special cancellation right). Retention offers cost money, so the business needs to know:

1. **Who** is likely to churn in the next 3 months?
2. **Why** (top drivers per customer, for the CRM / call agent)?
3. **Whom is it worth contacting**, given contact cost, offer cost and customer margin?
4. **How sensitive** are customer segments to price changes?

## Architecture

_Diagram coming in a later phase (`docs/architecture.png`)._

```
CSV files ──► Volume (landing) ──► Bronze (Delta, raw) ──► Silver (clean, typed, DQ checks)
                                                              │
                                                              ▼
                       MLflow registry ◄── Training ◄── Gold (customer features)
                       (churn_model@champion)                 │
                               │                              ▼
                               └──────────► Batch scoring Job ──► scores + reasons (→ CRM)
                                                              └──► Monitoring (PSI drift)
```

| Layer | Unity Catalog schema | Contents |
|---|---|---|
| Landing | `churn_bronze.landing` (Volume) | raw CSV files as delivered |
| Bronze | `churn_bronze` | raw tables, unchanged + ingestion metadata |
| Silver | `churn_silver` | cleaned, typed, deduplicated, quality-checked |
| Gold | `churn_gold` | one row per customer, point-in-time features |
| ML | `churn_ml` | scores, monitoring results, registered model |

## Dataset

BCG "PowerCo" SME churn dataset (Kaggle): `client_data.csv` (customer, contract, consumption, margins, churn flag within 3 months) and `price_data.csv` (monthly 2015 prices per customer).

**Limits:** a single snapshot (no true out-of-time validation), SME customers only, data from 2015. Raw data is **not** committed to this repo.

## Results

_Filled in after Phase 2–4: AUC / PR-AUC, lift in top 10%, top drivers, segments, price scenario, monitoring screenshot._

## Repo structure

```
notebooks/        thin Databricks notebooks (source .py format) calling src/
src/energy_churn/ tested Python package: features, quality, training, monitoring
tests/            pytest unit tests (local Spark)
docs/             setup, model card, monitoring, SAS migration
sas_example/      SAS → PySpark translation demo
```

## Local development

Requires Python 3.11 and Java 17 (for local PySpark tests).

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
pre-commit install
pytest
```

Databricks setup: see [docs/databricks_setup.md](docs/databricks_setup.md).

## Databricks Free Edition notes

| Feature | Status | Workaround |
|---|---|---|
| Serverless compute only | constraint | no custom clusters, no RDD API / `sparkContext` |
| Unity Catalog model registry | used | aliases (`@champion`) instead of legacy stages |
| _more as we go_ | | |

## What I'd do differently in production

_Filled in at the end._
