"""Silver: typed, cleaned, deduplicated. Truthful, but no business decisions yet."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

# Target Spark SQL type per column. Anything not listed stays a string.
CLIENT_SCHEMA: dict[str, str] = {
    "cons_12m": "bigint",
    "cons_gas_12m": "bigint",
    "cons_last_month": "bigint",
    "date_activ": "date",
    "date_end": "date",
    "date_modif_prod": "date",
    "date_renewal": "date",
    "forecast_cons_12m": "double",
    "forecast_cons_year": "bigint",
    "forecast_discount_energy": "double",
    "forecast_meter_rent_12m": "double",
    "forecast_price_energy_off_peak": "double",
    "forecast_price_energy_peak": "double",
    "forecast_price_pow_off_peak": "double",
    "has_gas": "boolean",  # raw values 't'/'f'; Spark casts these to true/false
    "imp_cons": "double",
    "margin_gross_pow_ele": "double",
    "margin_net_pow_ele": "double",
    "nb_prod_act": "int",
    "net_margin": "double",
    "num_years_antig": "int",
    "pow_max": "double",
    "churn": "int",
}

PRICE_SCHEMA: dict[str, str] = {
    "price_date": "date",
    "price_off_peak_var": "double",
    "price_peak_var": "double",
    "price_mid_peak_var": "double",
    "price_off_peak_fix": "double",
    "price_peak_fix": "double",
    "price_mid_peak_fix": "double",
}

# Columns where the source system writes the text "MISSING" instead of leaving it empty.
CLIENT_SENTINEL_COLS = ["channel_sales", "origin_up"]


def replace_sentinels(
    df: DataFrame, cols: list[str], sentinels: tuple[str, ...] = ("MISSING", "")
) -> DataFrame:
    """Turn placeholder strings (e.g. "MISSING", empty string) into real nulls in `cols`.

    Other columns must be untouched. Comparison is exact after trimming whitespace.
    Hint: F.when(<condition>, None).otherwise(F.col(c)); F.trim; Column.isin
    """
    return df.select(
        [
            F.when(F.trim(F.col(c)).isin(*sentinels), None).otherwise(F.col(c)).alias(c)
            if c in cols
            else F.col(c)
            for c in df.columns
        ]
    )


def cast_columns(df: DataFrame, schema: dict[str, str]) -> DataFrame:
    """Cast each column in `schema` to its target type; keep every other column as is.

    Must NOT raise on bad values even with ANSI mode on: an uncastable value becomes null
    (the quality checks then count those nulls). Column order must stay the same.
    Hint: F.expr(f"try_cast({col} AS {type})").alias(col), inside one df.select(...)
    """
    return df.select(
        [
            F.expr(f"try_cast({c} AS {schema[c]})").alias(c) if c in schema else F.col(c)
            for c in df.columns
        ]
    )


def deduplicate(df: DataFrame, keys: list[str], order_by: str) -> DataFrame:
    """Keep exactly one row per `keys`: the row with the LATEST `order_by` value.

    No helper column may remain in the output.
    Hint: Window.partitionBy(*keys).orderBy(F.col(order_by).desc()), F.row_number()
    (Why not df.dropDuplicates(keys)? It keeps an arbitrary row, so not reproducible.)
    """
    w = Window.partitionBy(*keys).orderBy(F.col(order_by).desc())
    return df.withColumn("_rn", F.row_number().over(w)).filter(F.col("_rn") == 1).drop("_rn")
