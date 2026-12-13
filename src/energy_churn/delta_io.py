"""Snapshot writes: (re)write one reference_date, keep all other months untouched."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType


def write_snapshot(
    spark: SparkSession, df: DataFrame, table: str, reference_date: str, comment: str = ""
) -> None:
    """Idempotent per month: re-running a month replaces only that month's rows."""
    writer = df.write.format("delta").mode("overwrite")
    if spark.catalog.tableExists(table):
        # Delta replaceWhere = atomic "delete this month + insert new rows".
        writer = writer.option("replaceWhere", f"reference_date = DATE'{reference_date}'")
    writer.saveAsTable(table)
    if comment:
        spark.sql(f"COMMENT ON TABLE {table} IS '{comment}'")


def align_to_schema(df: DataFrame, schema: StructType) -> DataFrame:
    """Cast df to `schema` (column order + types), e.g. after a round-trip through pandas.

    pandas stores missing numbers as NaN, Spark as null. Under ANSI mode, casting NaN to an
    integer column raises, so NaN is turned into null first.
    """
    src_types = dict(df.dtypes)
    cols = []
    for field in schema.fields:
        col = F.col(field.name)
        if src_types[field.name] in ("double", "float"):
            col = F.when(F.isnan(col), None).otherwise(col)
        cols.append(col.cast(field.dataType).alias(field.name))
    return df.select(cols)
