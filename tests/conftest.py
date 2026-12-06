import os
import sys

import pytest


@pytest.fixture(scope="session")
def spark():
    """Small local SparkSession for unit tests (same DataFrame API as Databricks)."""
    # On Windows, make Spark workers use this venv's Python.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    pytest.importorskip("pyspark", reason="pyspark not installed (pip install -e '.[dev]')")
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[1]")
        .appName("energy-churn-tests")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        # Databricks serverless runs with ANSI mode on: bad casts raise instead of
        # returning null. Mirror that locally so tests catch it.
        .config("spark.sql.ansi.enabled", "true")
        .getOrCreate()
    )
    yield session
    session.stop()
