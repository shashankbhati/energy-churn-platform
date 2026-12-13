"""Central naming for Unity Catalog objects.

One place to change catalog/schema names, so notebooks and jobs never hardcode them.
Override via environment variables (e.g. a separate catalog for dev vs prod).
"""

import os

CATALOG = os.getenv("ENERGY_CHURN_CATALOG", "workspace")

# Medallion layers as separate schemas -> permissions & retention can differ per layer.
SCHEMAS = {
    "bronze": "churn_bronze",  # raw, as-delivered
    "silver": "churn_silver",  # cleaned, typed, deduplicated
    "gold": "churn_gold",  # customer-level features
    "ml": "churn_ml",  # scores, monitoring results, registered models
}

LANDING_VOLUME = "landing"  # raw files land here (inside the bronze schema)

RAW_FILES = {
    "client": "client_data.csv",
    "price": "price_data.csv",
}

MODEL_NAME = "churn_model"

# Snapshot date: features may only use information known BEFORE this date.
# The label is "churned in the 3 months after it" (Jan-Mar 2016); prices cover 2015.
REFERENCE_DATE = "2016-01-01"
SIMULATED_NEXT_DATE = "2016-02-01"  # synthetic month used to demo drift monitoring

# Retention campaign economics (assumptions to agree with the business).
CAMPAIGN = {
    "contact_cost": 5.0,  # EUR per contact (call centre / outbound mix)
    "offer_cost": 20.0,  # EUR retention discount per contacted customer
    "save_rate": 0.30,  # share of contacted churners who stay thanks to the offer
    "value_years": 2,  # a saved customer is worth this many years of net margin
}


def table(layer: str, name: str) -> str:
    """Fully qualified three-part table name, e.g. workspace.churn_silver.client."""
    if layer not in SCHEMAS:
        raise ValueError(f"Unknown layer {layer!r}; expected one of {sorted(SCHEMAS)}")
    return f"{CATALOG}.{SCHEMAS[layer]}.{name}"


def landing_path(filename: str = "") -> str:
    """Path of a file in the landing Unity Catalog Volume."""
    base = f"/Volumes/{CATALOG}/{SCHEMAS['bronze']}/{LANDING_VOLUME}"
    return f"{base}/{filename}" if filename else base


def model_uri_name() -> str:
    """Three-part Unity Catalog model name used by the MLflow registry."""
    return f"{CATALOG}.{SCHEMAS['ml']}.{MODEL_NAME}"
