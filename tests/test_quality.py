import pytest

from energy_churn.quality import (
    CheckResult,
    DataQualityError,
    check_cast_failures,
    check_condition,
    check_not_null,
    check_unique,
    raise_on_errors,
    results_to_df,
)


@pytest.fixture
def clients(spark):
    return spark.createDataFrame(
        [("a", 0, 10), ("b", 1, -5), ("b", 2, 3), (None, 0, None)],
        "id string, churn int, cons int",
    )


def test_check_unique_counts_all_duplicate_rows(clients):
    assert check_unique(clients, ["id"], "t").failed_rows == 2


def test_check_not_null(clients):
    res = {r.check: r.failed_rows for r in check_not_null(clients, ["id", "cons"], "t")}
    assert res == {"not_null(id)": 1, "not_null(cons)": 1}


def test_check_condition_nulls_pass(clients):
    assert check_condition(clients, "churn_binary", "churn IN (0, 1)", "t").failed_rows == 1
    # cons is null in one row: not counted as a range violation
    assert check_condition(clients, "cons_non_negative", "cons >= 0", "t").failed_rows == 1


def test_check_cast_failures(spark):
    raw = spark.createDataFrame([("1",), ("x",), (None,)], "cons string")
    typed = spark.createDataFrame([(1,), (None,), (None,)], "cons int")
    (res,) = check_cast_failures(raw, typed, ["cons"], "t")
    assert res.failed_rows == 1


def test_raise_on_errors_only_for_failed_errors():
    raise_on_errors([CheckResult("t", "warn_check", "warn", 5)])  # warnings don't block
    with pytest.raises(DataQualityError, match="unique"):
        raise_on_errors([CheckResult("t", "unique(id)", "error", 2)])


def test_results_to_df(spark):
    df = results_to_df(spark, [CheckResult("t", "c", "error", 0)], run_id="r1")
    row = df.first()
    assert row["passed"] is True and row["run_id"] == "r1" and row["checked_at"] is not None
