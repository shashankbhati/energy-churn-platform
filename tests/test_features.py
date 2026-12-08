import datetime as dt

import pytest

from energy_churn.features import (
    CHANGE_COLS,
    churn_labels,
    contract_features,
    customer_features,
    price_change_features,
    price_level_features,
)

REF = "2016-01-01"
D = dt.date


@pytest.fixture
def client(spark):
    schema = (
        "id string, date_activ date, date_end date, date_modif_prod date, date_renewal date, "
        "cons_12m bigint, cons_gas_12m bigint, cons_last_month bigint, forecast_cons_12m double, "
        "forecast_cons_year bigint, forecast_discount_energy double, "
        "forecast_meter_rent_12m double, forecast_price_energy_off_peak double, "
        "forecast_price_energy_peak double, forecast_price_pow_off_peak double, "
        "has_gas boolean, imp_cons double, margin_gross_pow_ele double, "
        "margin_net_pow_ele double, nb_prod_act int, net_margin double, num_years_antig int, "
        "pow_max double, channel_sales string, origin_up string, churn int"
    )
    nums = (1200, 0, 100, 1.0, 1, 0.0, 1.0, 0.1, 0.1, 40.0)
    rest = (0.0, 1.0, 1.0, 1, 50.0, 3, 10.0)
    rows = [
        # modif before ref, renewal before ref
        ("a", D(2013, 1, 1), D(2016, 7, 1), D(2015, 6, 1), D(2015, 7, 1), *nums, True, *rest,
         "web", "camp1", 0),
        # modif and renewal AFTER ref (leakage -> must be masked); zero consumption
        ("b", D(2014, 1, 1), D(2016, 3, 1), D(2016, 1, 15), D(2016, 1, 20), 0, 0, 0,
         *nums[3:], False, *rest, None, None, 1),
    ]  # fmt: skip
    return spark.createDataFrame(rows, schema)


@pytest.fixture
def price(spark):
    def row(cid, month, off_var):
        return (cid, D(2015, month, 1), off_var, 0.1, 0.05, 40.0, 20.0, 10.0)

    rows = [row("a", m, 0.10) for m in range(1, 13)]
    rows[5] = row("a", 6, 0.13)  # spike in June
    rows[11] = row("a", 12, 0.12)  # December higher than January
    rows += [row("b", 1, 0.20), row("b", 3, 0.15)]  # missing months
    rows += [("a", D(2016, 1, 1), 9.9, 9.9, 9.9, 9.9, 9.9, 9.9)]  # after ref -> ignored
    cols = "id string, price_date date, " + ", ".join(
        f"{c} double"
        for c in [
            "price_off_peak_var",
            "price_peak_var",
            "price_mid_peak_var",
            "price_off_peak_fix",
            "price_peak_fix",
            "price_mid_peak_fix",
        ]
    )
    return spark.createDataFrame(rows, cols)


def _by_id(df):
    return {r["id"]: r for r in df.collect()}


# --- contract features (point-in-time) ---------------------------------------
def test_contract_features(client):
    r = _by_id(contract_features(client, REF))
    assert r["a"]["tenure_months"] == 36
    assert r["a"]["months_to_end"] == 6
    assert r["a"]["months_since_modif_prod"] == 7
    assert r["a"]["product_modified"] == 1


def test_dates_after_reference_are_masked(client):
    r = _by_id(contract_features(client, REF))["b"]
    assert r["months_since_modif_prod"] is None
    assert r["months_since_renewal"] is None
    assert r["product_modified"] == 0


# --- price features ------------------------------------------------------------
def test_price_level_ignores_prices_after_reference(price):
    r = _by_id(price_level_features(price, REF))["a"]
    assert r["n_price_months"] == 12
    assert r["price_off_peak_var_mean_3m"] == pytest.approx((0.10 + 0.10 + 0.12) / 3)


def test_price_change_features(price):  # <- your function
    out = price_change_features(price, REF)
    expected_cols = {f"{c}_change_12m" for c in CHANGE_COLS} | {
        f"{c}_max_mom_increase" for c in CHANGE_COLS
    }
    assert expected_cols <= set(out.columns)
    assert out.count() == 2  # one row per customer

    r = _by_id(out)
    assert r["a"]["price_off_peak_var_change_12m"] == pytest.approx(0.02)  # Dec - Jan
    assert r["a"]["price_off_peak_var_max_mom_increase"] == pytest.approx(0.03)  # May -> Jun
    # Customer b only has Jan and Mar: change uses first/last available month.
    assert r["b"]["price_off_peak_var_change_12m"] == pytest.approx(-0.05)


# --- full gold table ---------------------------------------------------------------
def test_customer_features_one_row_per_customer_no_label(client, price):
    gold = customer_features(client, price, REF)
    assert gold.count() == 2
    assert gold.select("id").distinct().count() == 2
    assert "churn" not in gold.columns  # label lives in its own table

    b = _by_id(gold)["b"]
    assert b["channel_sales"] == "unknown"
    assert b["cons_last_month_ratio"] is None  # zero consumption -> null, not an error
    assert b["reference_date"] == D(2016, 1, 1)


def test_churn_labels(client):
    assert {r["id"]: r["churn"] for r in churn_labels(client, REF).collect()} == {"a": 0, "b": 1}
