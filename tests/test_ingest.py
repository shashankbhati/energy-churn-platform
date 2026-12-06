import pytest

from energy_churn.ingest import read_raw_csv, standardize_column_names, with_ingestion_metadata


def test_read_raw_csv_keeps_everything_as_string(spark, tmp_path):
    csv = tmp_path / "client.csv"
    csv.write_text("id,cons_12m,date_activ\nabc,1234,2013-06-15\nxyz,not_a_number,2014-01-01\n")

    df = read_raw_csv(spark, str(csv))

    assert {t for _, t in df.dtypes} == {"string"}
    # A bad value must survive ingestion, not become null.
    assert df.filter("id = 'xyz'").first()["cons_12m"] == "not_a_number"


def test_standardize_column_names(spark):
    df = spark.createDataFrame([(1, 2, 3)], ["Customer ID", " cons_12m ", "Price (EUR)"])
    assert standardize_column_names(df).columns == ["customer_id", "cons_12m", "price_eur"]


def test_standardize_column_names_rejects_collisions(spark):
    df = spark.createDataFrame([(1, 2)], ["Price EUR", "price_eur"])
    with pytest.raises(ValueError, match="collide"):
        standardize_column_names(df)


def test_ingestion_metadata_added(spark):
    df = spark.createDataFrame([("a",)], ["id"])
    out = with_ingestion_metadata(df, "/Volumes/x/client_data.csv")
    row = out.first()
    assert row["_source_file"] == "/Volumes/x/client_data.csv"
    assert row["_ingested_at"] is not None
