"""Lightweight data quality checks.

Each check returns a CheckResult. Severity "error" blocks the pipeline (nothing is written);
"warn" is logged and the run continues. All results go to a Delta log table, so data quality
is observable over time (and feeds the Phase 4 monitoring).
"""

from dataclasses import asdict, dataclass

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


@dataclass(frozen=True)
class CheckResult:
    table: str
    check: str
    severity: str  # "error" | "warn"
    failed_rows: int
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.failed_rows == 0


class DataQualityError(Exception):
    pass


def check_unique(df: DataFrame, keys: list[str], table: str) -> CheckResult:
    """Rows that share their key with at least one other row."""
    dupes = df.groupBy(*keys).count().filter("count > 1").agg(F.sum("count")).first()[0]
    return CheckResult(table, f"unique({','.join(keys)})", "error", int(dupes or 0))


def check_not_null(df: DataFrame, cols: list[str], table: str) -> list[CheckResult]:
    counts = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first()
    return [CheckResult(table, f"not_null({c})", "error", int(counts[c] or 0)) for c in cols]


def check_condition(
    df: DataFrame, name: str, condition: str, table: str, severity: str = "error"
) -> CheckResult:
    """Rows violating a SQL condition. Nulls pass (they are covered by not_null checks)."""
    failed = df.filter(f"NOT ({condition})").count()
    return CheckResult(table, name, severity, failed, detail=condition)


def check_cast_failures(
    raw: DataFrame, typed: DataFrame, cols: list[str], table: str, severity: str = "warn"
) -> list[CheckResult]:
    """Values that were present in raw but became null after casting (= unparseable)."""

    def null_counts(df: DataFrame):
        return df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]).first()

    before, after = null_counts(raw), null_counts(typed)
    return [
        CheckResult(table, f"cast_ok({c})", severity, int((after[c] or 0) - (before[c] or 0)))
        for c in cols
    ]


def raise_on_errors(results: list[CheckResult]) -> None:
    failed = [r for r in results if r.severity == "error" and not r.passed]
    if failed:
        lines = "\n".join(f"  {r.table}: {r.check} -> {r.failed_rows} rows" for r in failed)
        raise DataQualityError(f"{len(failed)} blocking data quality check(s) failed:\n{lines}")


def results_to_df(spark: SparkSession, results: list[CheckResult], run_id: str) -> DataFrame:
    rows = [{**asdict(r), "passed": r.passed, "run_id": run_id} for r in results]
    schema = (
        "table string, check string, severity string, failed_rows bigint, detail string, "
        "passed boolean, run_id string"
    )
    return spark.createDataFrame(rows, schema).withColumn("checked_at", F.current_timestamp())
