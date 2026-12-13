# Migrating SAS customer models to Databricks

**Principle: replicate first, improve later.** The first goal is the *same scores* on the new platform, so the business can trust the migration. Improvements, like LightGBM instead of logistic regression, come afterwards as normal model releases, through the champion/challenger gate.

## 1. Inventory
For each SAS model, record:
- **Inputs:** libraries and tables, upstream jobs, how often they refresh.
- **Logic:** DATA steps, macros, formats, PROC steps.
- **Outputs and consumers:** CRM, reports, pricing.
- **Schedule and owner.**
- **Business criticality and how often it's used.** Retire dead models instead of migrating them.

## 2. Rebuild: how SAS maps to Databricks

| SAS | Databricks |
|---|---|
| `LIBNAME` / SAS datasets | Unity Catalog schemas / Delta tables |
| DATA step | PySpark DataFrame transformations (`src/` package) |
| `PROC SQL` | Spark SQL |
| `PROC SORT NODUPKEY` | `row_number()` window (deterministic) or `dropDuplicates` |
| Macros (`%let`, `%macro`) | Python functions, config, job parameters |
| Formats / informats | Explicit casts and mapping tables |
| `PROC LOGISTIC` | scikit-learn `LogisticRegression(penalty=None)` or statsmodels `Logit` (for p-values) |
| `PROC SCORE` / `SCORE` statement | Model loaded from the MLflow registry, batch scoring notebook |
| SAS scheduler / cron | Databricks Jobs |
| SAS logs | Job run history + quality / monitoring Delta tables |

## 3. Semantic traps that change numbers (see [sas_example/](../sas_example/))

| Trap | SAS behaviour | Translation |
|---|---|---|
| Month differences | `intck('month', …)` counts **boundaries crossed** (31 Jan → 1 Feb = 1) | `year*12 + month` difference, **not** `months_between` |
| Missing values | Missing is the *smallest* number: `if x < 0` is true for missing | Spark null makes comparisons null, so write explicit null handling |
| Division by zero | Missing value plus a log note | Under ANSI mode it's an error: use `try_divide` or a `when` guard |
| PROC LOGISTIC and missing values | Rows with any missing predictor are **silently dropped** | Drop them explicitly to replicate, then document and improve (imputation) |
| Regularisation | Plain maximum likelihood | sklearn's default is L2 with `C=1.0`, so set `penalty=None` |
| Class coding | `param=ref ref='x'` | One-hot with the same reference level dropped |
| Duplicates | `NODUPKEY` keeps the first row *in sort order* | Make the ordering explicit |

## 4. Parallel run and compare
Run SAS and Databricks **side by side for 2–3 monthly cycles** on the same inputs:
- **Row counts and feature-by-feature comparison:** distributions, nulls, exact matches on keys.
- **Score agreement:** per-customer absolute difference in probability (for example, 99% of customers within 0.001), and the same top-decile membership.
- **Explain every difference** before sign-off. They almost always come from one of the traps above.

## 5. Improve
Once parity is signed off, the Databricks version becomes the baseline champion. Improvements then go through the normal process: a challenger, the gate, monitoring.

## 6. Switch and retire
- Point consumers (CRM, reports) to the new Delta outputs.
- Keep SAS read-only for one more cycle as a fallback.
- Then archive the code, outputs and documentation, and decommission it. Licence savings are often part of the business case.
