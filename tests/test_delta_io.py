import pandas as pd

from energy_churn.delta_io import align_to_schema


def test_align_to_schema_turns_nan_into_null(spark):
    target = spark.createDataFrame([(1, "a")], "months int, id string").schema
    # pandas round-trip: int column with a missing value became float with NaN, order changed
    pdf = pd.DataFrame({"id": ["a", "b"], "months": [3.0, float("nan")]})
    out = align_to_schema(spark.createDataFrame(pdf), target)

    assert out.columns == ["months", "id"]
    assert dict(out.dtypes) == {"months": "int", "id": "string"}
    rows = {r["id"]: r["months"] for r in out.collect()}  # would raise under ANSI without fix
    assert rows == {"a": 3, "b": None}
