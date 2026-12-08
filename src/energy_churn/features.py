"""Gold: one row per customer, features as known at the reference (snapshot) date.

Point-in-time rule: a feature may only use information dated BEFORE reference_date.
Anything dated on/after it lies in the label window (the 3 months we predict) -> masked.
"""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

PRICE_COLS = [
    "price_off_peak_var",
    "price_peak_var",
    "price_mid_peak_var",
    "price_off_peak_fix",
    "price_peak_fix",
    "price_mid_peak_fix",
]
# Price change features only for the two periods every tariff has.
CHANGE_COLS = ["price_off_peak_var", "price_peak_var", "price_off_peak_fix", "price_peak_fix"]

CLIENT_NUMERIC_COLS = [
    "cons_12m",
    "cons_gas_12m",
    "cons_last_month",
    "forecast_cons_12m",
    "forecast_cons_year",
    "forecast_discount_energy",
    "forecast_meter_rent_12m",
    "forecast_price_energy_off_peak",
    "forecast_price_energy_peak",
    "forecast_price_pow_off_peak",
    "imp_cons",
    "margin_gross_pow_ele",
    "margin_net_pow_ele",
    "nb_prod_act",
    "net_margin",
    "num_years_antig",
    "pow_max",
]
CATEGORICAL_COLS = ["channel_sales", "origin_up"]


def _ref(reference_date: str):
    return F.to_date(F.lit(reference_date))


def prices_before(price: DataFrame, reference_date: str) -> DataFrame:
    """Point-in-time filter: only prices dated before the snapshot."""
    return price.filter(F.col("price_date") < _ref(reference_date))


def contract_features(client: DataFrame, reference_date: str) -> DataFrame:
    """Tenure and contract timing. Dates after the snapshot are masked (leakage)."""
    ref = _ref(reference_date)

    def known(col: str):
        return F.when(F.col(col) < ref, F.col(col))  # null if dated on/after snapshot

    modif, renewal = known("date_modif_prod"), known("date_renewal")
    return client.select(
        "id",
        F.floor(F.months_between(ref, "date_activ")).cast("int").alias("tenure_months"),
        # date_end is the *contractual* end date, fixed at signing -> known at snapshot.
        F.ceil(F.months_between("date_end", ref)).cast("int").alias("months_to_end"),
        F.floor(F.months_between(ref, modif)).cast("int").alias("months_since_modif_prod"),
        (modif.isNotNull() & (modif != F.col("date_activ"))).cast("int").alias("product_modified"),
        F.floor(F.months_between(ref, renewal)).cast("int").alias("months_since_renewal"),
    )


def price_level_features(price: DataFrame, reference_date: str) -> DataFrame:
    """Average price level (12 months and last 3 months), volatility and period spreads."""
    ref = _ref(reference_date)
    recent = F.col("price_date") >= F.add_months(ref, -3)

    aggs = [F.count("*").alias("n_price_months")]
    for c in PRICE_COLS:
        aggs += [
            F.avg(c).alias(f"{c}_mean_12m"),
            F.avg(F.when(recent, F.col(c))).alias(f"{c}_mean_3m"),
            F.stddev(c).alias(f"{c}_std_12m"),
        ]
    return (
        prices_before(price, reference_date)
        .groupBy("id")
        .agg(*aggs)
        .withColumns(
            {
                "spread_off_peak_peak_var": F.col("price_off_peak_var_mean_12m")
                - F.col("price_peak_var_mean_12m"),
                "spread_peak_mid_peak_var": F.col("price_peak_var_mean_12m")
                - F.col("price_mid_peak_var_mean_12m"),
                "spread_off_peak_peak_fix": F.col("price_off_peak_fix_mean_12m")
                - F.col("price_peak_fix_mean_12m"),
            }
        )
    )


def price_change_features(price: DataFrame, reference_date: str) -> DataFrame:
    """How much did each customer's price move during the year? One row per id.

    {c}_change_12m      latest price minus earliest price (robust to missing months)
    {c}_max_mom_increase biggest single month-over-month change
    """
    p = prices_before(price, reference_date)

    # Window: each customer's rows, in date order. Used by lag() below.
    w = Window.partitionBy("id").orderBy("price_date")

    # Month-over-month change: this month's price minus the previous month's.
    # lag(c) = "the value of c in the previous row of the window".
    p = p.withColumns({f"{c}_mom": F.col(c) - F.lag(c).over(w) for c in CHANGE_COLS})

    return p.groupBy("id").agg(
        # max_by(c, date) = value of c on the latest date. Its opposite gives the earliest.
        *[
            (F.max_by(c, "price_date") - F.min_by(c, "price_date")).alias(f"{c}_change_12m")
            for c in CHANGE_COLS
        ],
        # Biggest month-over-month change across the year.
        *[F.max(f"{c}_mom").alias(f"{c}_max_mom_increase") for c in CHANGE_COLS],
    )


def customer_features(client: DataFrame, price: DataFrame, reference_date: str) -> DataFrame:
    """The gold feature table: one row per customer, no label."""
    base = client.select(
        "id",
        *CLIENT_NUMERIC_COLS,
        F.col("has_gas").cast("int").alias("has_gas"),
        # Business decision (gold, not silver): unknown channel/campaign is its own category.
        *[F.coalesce(F.col(c), F.lit("unknown")).alias(c) for c in CATEGORICAL_COLS],
        # try_divide: null instead of an ANSI divide-by-zero error for zero consumption.
        F.expr("try_divide(cons_last_month, cons_12m / 12)").alias("cons_last_month_ratio"),
        F.expr("try_divide(net_margin, cons_12m)").alias("net_margin_per_kwh"),
    )
    return (
        base.join(contract_features(client, reference_date), "id")
        .join(price_level_features(price, reference_date), "id", "left")
        .join(price_change_features(price, reference_date), "id", "left")
        .withColumn("reference_date", _ref(reference_date))
    )


def churn_labels(client: DataFrame, reference_date: str) -> DataFrame:
    """Labels kept apart from features: in production they arrive months later."""
    return client.select("id", _ref(reference_date).alias("reference_date"), "churn")
