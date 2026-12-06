import datetime as dt

from energy_churn.silver import cast_columns, deduplicate, replace_sentinels


# --- replace_sentinels ------------------------------------------------------
def test_replace_sentinels_to_null(spark):
    df = spark.createDataFrame(
        [("a", "MISSING", "x"), ("b", "web", "MISSING"), ("c", "", "y"), ("d", " MISSING ", "z")],
        ["id", "channel", "origin"],
    )
    out = replace_sentinels(df, ["channel"]).orderBy("id").collect()

    assert [r["channel"] for r in out] == [None, "web", None, None]
    # Columns not listed are untouched, even if they contain the sentinel.
    assert [r["origin"] for r in out] == ["x", "MISSING", "y", "z"]


def test_replace_sentinels_keeps_columns(spark):
    df = spark.createDataFrame([("a", "MISSING")], ["id", "channel"])
    assert replace_sentinels(df, ["channel"]).columns == ["id", "channel"]


# --- cast_columns -------------------------------------------------------------
def test_cast_columns_types(spark):
    df = spark.createDataFrame(
        [("id1", "123", "2015-06-01", "0.5", "t", "keep")],
        ["id", "cons", "date_end", "margin", "has_gas", "other"],
    )
    schema = {"cons": "bigint", "date_end": "date", "margin": "double", "has_gas": "boolean"}

    out = cast_columns(df, schema)

    assert out.columns == df.columns  # order preserved
    assert dict(out.dtypes) == {
        "id": "string",
        "cons": "bigint",
        "date_end": "date",
        "margin": "double",
        "has_gas": "boolean",
        "other": "string",
    }
    row = out.first()
    assert row["cons"] == 123
    assert row["date_end"] == dt.date(2015, 6, 1)
    assert row["has_gas"] is True


def test_cast_columns_bad_value_becomes_null_not_error(spark):
    # With ANSI mode on (like Databricks), a plain .cast() would raise here.
    df = spark.createDataFrame([("not_a_number", "2015-13-45")], ["cons", "date_end"])
    row = cast_columns(df, {"cons": "bigint", "date_end": "date"}).first()
    assert row["cons"] is None
    assert row["date_end"] is None


# --- deduplicate --------------------------------------------------------------
def test_deduplicate_keeps_latest(spark):
    df = spark.createDataFrame(
        [
            ("a", "2015-01-01", 1.0, "2024-01-01"),
            ("a", "2015-01-01", 2.0, "2024-02-01"),  # newer delivery -> keep
            ("a", "2015-02-01", 3.0, "2024-01-01"),
            ("b", "2015-01-01", 4.0, "2024-01-01"),
        ],
        ["id", "price_date", "price", "_ingested_at"],
    )
    out = deduplicate(df, ["id", "price_date"], "_ingested_at")

    assert out.columns == df.columns  # no helper column left behind
    assert out.count() == 3
    kept = out.filter("id = 'a' AND price_date = '2015-01-01'").first()
    assert kept["price"] == 2.0
