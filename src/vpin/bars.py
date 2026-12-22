# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Volume bucketing and per-bar aggregation.

VPIN is defined on buckets of equal traded volume rather than equal clock time.
Each trade is assigned whole to the bucket containing its cumulative-volume
endpoint, so bucket volumes differ from the target by at most one trade's size.
MEASURED on BTCUSDT 2026-09-20 that gives a bucket-volume CV of ~5.6%, not the
sub-0.1% a naive average-trade-size argument predicts: some buckets are filled
by a few large trades rather than thousands of small ones, so a single trade
straddling a boundary can carry several percent of a bucket. Splitting trades
across boundaries would remove this, at the cost of a trade no longer having a
single sign. Whether it changes any result is an open robustness check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def volume_bar_ids(qty: np.ndarray, bar_volume: float) -> np.ndarray:
    if bar_volume <= 0:
        raise ValueError(f"bar_volume must be positive, got {bar_volume}")
    cum = np.cumsum(np.asarray(qty, dtype=float))
    return np.floor(cum / bar_volume).astype(np.int64)


def aggregate(df: pd.DataFrame, bar_id: np.ndarray,
              tick_sign: np.ndarray, drop_last: bool = True) -> pd.DataFrame:
    """Collapse the tape into one row per volume bucket.

    Returns true / tick-rule buy-volume fractions per bucket plus the price
    change BVC needs. The final bucket is dropped by default because it is
    partially filled and its volume is not comparable to the others.
    """
    work = pd.DataFrame({
        "bar": np.asarray(bar_id),
        "time": df["time"].to_numpy(),
        "price": df["price"].to_numpy(),
        "qty": df["qty"].to_numpy(),
        "true_sign": df["true_sign"].to_numpy(),
        "tick_sign": np.asarray(tick_sign),
    })
    work["true_buy_qty"] = np.where(work["true_sign"] == 1, work["qty"], 0.0)
    work["tick_buy_qty"] = np.where(work["tick_sign"] == 1, work["qty"], 0.0)

    g = work.groupby("bar", sort=True)
    bars = pd.DataFrame({
        "trades": g.size(),
        "volume": g["qty"].sum(),
        "t_start": g["time"].first(),
        "t_end": g["time"].last(),
        "p_open": g["price"].first(),
        "p_close": g["price"].last(),
        "p_high": g["price"].max(),
        "p_low": g["price"].min(),
        "true_buy_qty": g["true_buy_qty"].sum(),
        "tick_buy_qty": g["tick_buy_qty"].sum(),
    })
    bars["true_buy_frac"] = bars["true_buy_qty"] / bars["volume"]
    bars["tick_buy_frac"] = bars["tick_buy_qty"] / bars["volume"]
    bars["dp"] = bars["p_close"].diff()
    bars["duration_s"] = (bars["t_end"] - bars["t_start"]) / 1000.0

    if drop_last and len(bars) > 1:
        bars = bars.iloc[:-1]
    return bars.reset_index()
