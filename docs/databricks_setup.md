# Databricks Free Edition setup

## 1. Accounts
- **Databricks Free Edition:** sign up at https://www.databricks.com/learn/free-edition (it's not the old "Community Edition", and it's not the 14-day trial).
- **Kaggle:** sign up at https://www.kaggle.com, search "PowerCo churn BCG", and download `client_data.csv` and `price_data.csv`.

## 2. Connect GitHub to Databricks
1. In Databricks, go to **Settings → Linked accounts → Git integration**, choose GitHub, and either link your account or use a fine-grained PAT that only has access to this repo (least privilege).
2. Go to **Workspace → Users → your user → Create → Git folder**, paste the repo URL and create it.
3. Pull and push from the Git folder UI. Do all edits on a branch, never directly on `main`.

## 3. Create schemas and the Volume
Open `notebooks/00_setup.py` in the Git folder and run it on serverless compute. It creates:
- `workspace.churn_bronze`, `churn_silver`, `churn_gold`, `churn_ml`
- Volume `workspace.churn_bronze.landing`

## 4. Upload raw data
Go to **Catalog → workspace → churn_bronze → Volumes → landing → Upload to this volume** and upload both CSVs. Then re-run the last cell of `00_setup.py`. Both files should show a size, not `MISSING`.

## Unity Catalog in 30 seconds
- Names have three parts: `catalog.schema.table`. Free Edition gives you the `workspace` catalog.
- **Tables** hold structured data in Delta format. **Volumes** hold files (CSV, images). **Models** are registered into a schema as well.
- Permissions are set on any level (catalog, schema, table) and enforced centrally. Lineage is tracked automatically.
