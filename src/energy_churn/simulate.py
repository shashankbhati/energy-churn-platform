"""Simulate next month's gold snapshot (we have only one real snapshot).

Everyone ages by one month, and a share of customers receives a price-increase letter:
the classic trigger for the special cancellation right (Sonderkuendigungsrecht) in Germany.
Used to show the monitoring catching input drift. Clearly synthetic: never mix into training.
"""

import numpy as np
import pandas as pd

VAR_PRICES = ["price_off_peak_var", "price_peak_var", "price_mid_peak_var"]


def simulate_next_month(
    gold: pd.DataFrame,
    price_increase: float = 0.12,
    share_affected: float = 0.4,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = gold.copy()
    # Plain dates, not timestamps: a timezone-naive timestamp gets shifted by the local
    # timezone on its way into Spark (2016-02-01 00:00 CET -> 2016-01-31 in UTC).
    df["reference_date"] = (pd.to_datetime(df["reference_date"]) + pd.DateOffset(months=1)).dt.date

    # Time moves on by one month.
    for col in ["tenure_months", "months_since_modif_prod", "months_since_renewal"]:
        df[col] = df[col] + 1
    df["months_to_end"] = df["months_to_end"] - 1

    # Price-increase letter for a random share of customers.
    hit = rng.random(len(df)) < share_affected
    for p in VAR_PRICES:
        step = df[f"{p}_mean_12m"] * price_increase
        df.loc[hit, f"{p}_mean_3m"] = df.loc[hit, f"{p}_mean_3m"] * (1 + price_increase)
        if f"{p}_change_12m" in df:
            df.loc[hit, f"{p}_change_12m"] = df.loc[hit, f"{p}_change_12m"] + step[hit]
        if f"{p}_max_mom_increase" in df:
            df.loc[hit, f"{p}_max_mom_increase"] = np.maximum(
                df.loc[hit, f"{p}_max_mom_increase"], step[hit]
            )
    df["simulated_price_letter"] = hit
    return df
