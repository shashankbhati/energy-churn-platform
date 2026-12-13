"""Model evaluation: ranking metrics for imbalanced churn data + campaign economics."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _top_k_mask(score: np.ndarray, fraction: float) -> np.ndarray:
    n = max(1, int(round(fraction * len(score))))
    mask = np.zeros(len(score), dtype=bool)
    mask[np.argsort(-score, kind="stable")[:n]] = True
    return mask


def precision_at(y_true: np.ndarray, score: np.ndarray, fraction: float = 0.1) -> float:
    """Churn rate among the top `fraction` highest-scored customers."""
    return float(np.asarray(y_true)[_top_k_mask(score, fraction)].mean())


def lift_at(y_true: np.ndarray, score: np.ndarray, fraction: float = 0.1) -> float:
    """How many times more churners in the top `fraction` than at random. 1.0 = no skill."""
    return precision_at(y_true, score, fraction) / float(np.mean(y_true))


def classification_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "brier": float(brier_score_loss(y_true, score)),
        "precision_top10": precision_at(y_true, score, 0.1),
        "lift_top10": lift_at(y_true, score, 0.1),
    }


def calibration_table(y_true: np.ndarray, score: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed churn rate per score decile (well calibrated = equal)."""
    df = pd.DataFrame({"y": y_true, "p": score})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    return (
        df.groupby("bin")
        .agg(customers=("y", "size"), predicted=("p", "mean"), observed=("y", "mean"))
        .reset_index()
    )


def lift_table(y_true: np.ndarray, score: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Decile 1 = highest scores. Cumulative lift and share of all churners captured."""
    df = pd.DataFrame({"y": y_true, "p": score}).sort_values("p", ascending=False)
    df["decile"] = np.arange(len(df)) * bins // len(df) + 1
    t = df.groupby("decile").agg(customers=("y", "size"), churners=("y", "sum")).reset_index()
    t["churn_rate"] = t["churners"] / t["customers"]
    t["lift"] = t["churn_rate"] / df["y"].mean()
    t["cum_churners_captured"] = t["churners"].cumsum() / df["y"].sum()
    return t


def campaign_profit_table(
    y_true: np.ndarray,
    score: np.ndarray,
    customer_value: np.ndarray,
    contact_cost: float,
    offer_cost: float,
    save_rate: float,
    depths: tuple[float, ...] = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0),
) -> pd.DataFrame:
    """Expected profit of a retention campaign that contacts the top-`depth` customers.

    Business logic (one row per depth):
      - every contacted customer costs contact_cost (call) + offer_cost (discount)
        -> non-churners we contact are pure cost: that's why ranking quality matters
      - of the real churners we contact, a share `save_rate` is convinced to stay
      - a saved customer is worth their `customer_value` (e.g. margin over 2 years)
    """
    order = np.argsort(-score, kind="stable")
    y = np.asarray(y_true)[order]
    value = np.asarray(customer_value)[order]
    s = np.asarray(score)[order]

    rows = []
    for depth in depths:
        n = max(1, int(round(depth * len(y))))
        churners = int(y[:n].sum())

        # Value of the churners we reach AND save. y[:n] is 1 for churners, 0 otherwise.
        saved_value = save_rate * float((y[:n] * value[:n]).sum())
        # Everyone we contact costs the call plus the offer.
        cost = n * (contact_cost + offer_cost)
        profit = saved_value - cost

        rows.append(
            {
                "depth": depth,
                "contacted": n,
                "score_threshold": float(s[n - 1]),
                "churners_reached": churners,
                "precision": churners / n,
                "recall": churners / max(1, int(y.sum())),
                "saved_value": saved_value,
                "cost": cost,
                "profit": profit,
            }
        )
    return pd.DataFrame(rows)


def customer_value(net_margin: pd.Series, value_years: float) -> np.ndarray:
    """Value of keeping a customer: their net margin over `value_years` (negatives -> 0)."""
    return (net_margin.clip(lower=0).fillna(0) * value_years).to_numpy()


def best_campaign_depth(profit_table: pd.DataFrame) -> pd.Series:
    """The row (depth / score threshold) with the highest expected profit."""
    return profit_table.loc[profit_table["profit"].idxmax()]
