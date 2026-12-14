# Running this platform on Microsoft Azure

This project was built on **Databricks Free Edition**. **Azure Databricks** is the same platform (Spark, Delta Lake, Unity Catalog, MLflow, Jobs), so the code and the MLOps flow carry over unchanged. This page describes the Azure infrastructure around it, as an energy supplier would run it.

## Target architecture

```mermaid
flowchart LR
    subgraph SRC [Source systems]
        SAP[Billing / CRM<br/>e.g. SAP IS-U]
        MKT[Market prices]
    end
    SAP -->|Azure Data Factory<br/>daily/monthly copy| ADLS
    MKT -->|ADF| ADLS
    subgraph AZ [Azure subscription, EU region]
        ADLS[(ADLS Gen2<br/>landing / bronze / silver / gold<br/>containers)]
        KV[Key Vault<br/>secrets]
        subgraph DBX [Azure Databricks: dev / test / prod workspaces]
            UC[Unity Catalog<br/>external locations on ADLS]
            JOB[Jobs: pipeline,<br/>scoring, monitoring]
            MLF[MLflow + UC model registry<br/>@champion]
            SRV[Model Serving endpoint<br/>optional, real-time]
            SQL[SQL warehouse]
        end
        MON[Azure Monitor /<br/>Log Analytics]
    end
    ADLS <--> UC
    KV -.secret scope.-> JOB
    JOB --> MLF
    MLF --> SRV
    JOB -->|scores + reasons| CRM[CRM / campaign tool]
    SQL --> PBI[Power BI<br/>monitoring and results]
    JOB -.logs, alerts.-> MON
    GH[GitHub / Azure DevOps<br/>CI/CD + Asset Bundles] -->|deploy via<br/>service principal| DBX
```

## From Free Edition to Azure

| Concern | In this repo (Free Edition) | On Azure |
|---|---|---|
| **Ingestion** | Manual upload to a UC Volume | **Azure Data Factory** (or Databricks Lakeflow Connect) copies from source systems into **ADLS Gen2** on a schedule |
| **Storage** | Databricks-managed storage | **ADLS Gen2** in our own subscription. Unity Catalog **external locations** plus a storage credential (managed identity, no keys). |
| **Governance** | `workspace` catalog | One UC metastore per region. Catalogs per environment (`churn_dev`, `churn_prod`). Grants to **Entra ID groups**. Column masks for personal data. |
| **Identity** | Personal login | **Service principals** run jobs and deployments. Humans get read access to prod. |
| **Secrets** | None needed | **Key Vault**-backed secret scope (`dbutils.secrets.get`), never in code or logs |
| **Compute** | Serverless | Serverless or job clusters with auto-termination. Cluster policies cap cost. |
| **Deployment** | Notebooks run from a Git folder | **Databricks Asset Bundles** (`databricks.yml`) deployed by GitHub Actions / Azure DevOps, using OIDC federation (no stored secrets): dev → test → prod |
| **Serving** | Monthly batch to a Delta table | Same batch job (the main use case). Optional **Databricks Model Serving** or **Azure ML managed online endpoint** for real-time needs, such as a risk lookup during a call-centre call. |
| **Reporting** | Notebook charts | **Power BI** on a Databricks SQL warehouse: scores, contacts, PSI trends, data quality |
| **Monitoring and alerts** | Notebook output, `monitoring_psi` table | Job failure alerts (email / Teams). Log Analytics. Databricks Lakehouse Monitoring or our PSI tables feeding alerts. |
| **Networking** | Public | VNet injection, private endpoints for storage and Key Vault, no public IPs |
| **Compliance (GDPR)** | Hashed SME data | EU region (e.g. Germany West Central / West Europe), data minimisation, retention policies, audit logs, documented legal basis for model use |

## What changes in the code

Very little, by design:
- `config.CATALOG` comes from `ENERGY_CHURN_CATALOG`. The same code runs against `churn_dev` or `churn_prod`.
- `config.landing_path()` would point to a Volume on an external location (or an `abfss://landing@<account>.dfs.core.windows.net/` path).
- Libraries are declared per job environment instead of `%pip` in notebooks.
- Jobs are defined in `databricks.yml` instead of the UI, so they're reviewed in pull requests like the rest of the code.

## Batch vs real-time

Churn risk changes slowly, and retention campaigns run monthly. **Batch scoring is the right default**: it's cheap, simple and auditable. A real-time endpoint is only worth its always-on cost when a decision has to happen *during* an interaction, for example showing a call agent a live risk score, or pricing a quote on the website.

## Rough cost drivers

- Databricks DBUs for job runs: a monthly pipeline plus scoring for around a million customers takes minutes of compute.
- SQL warehouse uptime for Power BI (use auto-stop).
- An always-on serving endpoint, the main cost risk, so only if there's a real-time need.
- Storage is negligible at this scale.
