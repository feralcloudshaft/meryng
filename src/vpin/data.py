# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Loading Binance USD-M futures daily trade dumps.

Sign convention, which everything downstream depends on:

    is_buyer_maker == True   ->  the BUYER was the maker, so the SELLER
                                 crossed the spread  ->  sell-initiated, -1
    is_buyer_maker == False  ->  the buyer was the taker
                                 ->  buy-initiated, +1

This is ground truth reported by the exchange. It is the thing the whole
project exists to compare estimators against, so it is asserted, not assumed.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["id", "price", "qty", "quote_qty", "time", "is_buyer_maker"]


def load_trades(zip_path: str | Path) -> pd.DataFrame:
    """Read one daily trades zip into a validated frame with a true_sign column."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected exactly one csv in {zip_path.name}, found {names}")
        with z.open(names[0]) as fh:
            df = pd.read_csv(
                fh,
                dtype={"id": "int64", "price": "float64", "qty": "float64",
                       "quote_qty": "float64", "time": "int64", "is_buyer_maker": "string"},
            )

    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{zip_path.name} missing columns: {sorted(missing)}")

    ibm = df["is_buyer_maker"].str.lower()
    if not ibm.isin(["true", "false"]).all():
        bad = sorted(set(ibm) - {"true", "false"})
        raise ValueError(f"unexpected is_buyer_maker values: {bad[:5]}")
    df["is_buyer_maker"] = ibm.eq("true").to_numpy()

    # Ground truth: +1 buy-initiated, -1 sell-initiated.
    df["true_sign"] = np.where(df["is_buyer_maker"], -1, 1).astype(np.int8)

    validate(df, zip_path.name)
    return df


def validate(df: pd.DataFrame, label: str = "") -> None:
    """Fail loudly on anything that would silently corrupt downstream results."""
    if df.empty:
        raise ValueError(f"{label}: empty")
    if df[["price", "qty", "time"]].isna().any().any():
        raise ValueError(f"{label}: nulls in price/qty/time")
    if (df["qty"] <= 0).any():
        raise ValueError(f"{label}: non-positive quantities")
    if (df["price"] <= 0).any():
        raise ValueError(f"{label}: non-positive prices")
    if not df["time"].is_monotonic_increasing:
        raise ValueError(f"{label}: timestamps not monotonic -- do not proceed, "
                         "bar construction assumes tape order")
    if not df["id"].is_monotonic_increasing:
        raise ValueError(f"{label}: trade ids not monotonic")


def summarise(df: pd.DataFrame) -> dict:
    t0, t1 = int(df["time"].iloc[0]), int(df["time"].iloc[-1])
    return {
        "trades": len(df),
        "first_ms": t0,
        "last_ms": t1,
        "span_hours": round((t1 - t0) / 3.6e6, 3),
        "volume": float(df["qty"].sum()),
        "true_buy_frac": float((df["true_sign"] == 1).mean()),
        "true_buy_vol_frac": float(df.loc[df["true_sign"] == 1, "qty"].sum() / df["qty"].sum()),
        "price_lo": float(df["price"].min()),
        "price_hi": float(df["price"].max()),
    }
