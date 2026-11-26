import pytest

from energy_churn import config


def test_table_names_are_three_part():
    assert config.table("silver", "client") == "workspace.churn_silver.client"


def test_unknown_layer_rejected():
    with pytest.raises(ValueError):
        config.table("platinum", "client")


def test_landing_path():
    assert config.landing_path("client_data.csv") == (
        "/Volumes/workspace/churn_bronze/landing/client_data.csv"
    )


def test_local_spark_works(spark):
    df = spark.createDataFrame([(1, "a"), (2, "b")], ["id", "val"])
    assert df.count() == 2
