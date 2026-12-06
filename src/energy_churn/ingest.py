"""Bronze ingestion: land raw files as Delta tables, unchanged except for lineage columns."""

import re

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def read_raw_csv(spark: SparkSession, path: str) -> DataFrame:
    """Read a CSV with every column as string.

    No schema inference in bronze: type casting happens explicitly (and tested) in silver,
    so a malformed value can never be silently turned into null on ingestion.
    """
    return spark.read.option("header", True).option("inferSchema", False).csv(path)


def _clean_name(name: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip().lower())
    return name.strip("_")


def standardize_column_names(df: DataFrame) -> DataFrame:
    """lower_snake_case column names (Delta rejects spaces and ' ,;{}()=' in names)."""
    new_names = [_clean_name(c) for c in df.columns]
    if len(set(new_names)) != len(new_names):
        raise ValueError(f"Column names collide after cleaning: {new_names}")
    return df.toDF(*new_names)


def with_ingestion_metadata(df: DataFrame, source_file: str) -> DataFrame:
    """Add lineage columns so every row can be traced to its delivery."""
    return df.withColumn("_ingested_at", F.current_timestamp()).withColumn(
        "_source_file", F.lit(source_file)
    )
