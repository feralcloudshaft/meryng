# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Multi-day bar construction with strictly trailing calibration.

Two parameters in this study could quietly use information from the future, and
both are handled here rather than in the analysis scripts so no script can get
it wrong independently:

  bucket volume -- conventionally derived from daily volume. Using day d's own
      volume to size day d's buckets is look-ahead. Here day d is sized from
      day d-1. The first day therefore has no honest calibration and is used
      only to calibrate the second; its own bars are flagged `warmup` and
      excluded from results.

  BVC sigma -- an expanding standard deviation of bar price changes, shifted by
      one bar so the current bar never informs its own classification.

Bars never span a day boundary (each day is bucketed independently), but the
price-change series is continuous across boundaries, which is correct: crypto
perps trade 24/7, so there is no overnight gap to break.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import bars as B, data as D, metrics as M, signs as S

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def day_of(path) -> str:
    m = DATE_RE.search(Path(path).name)
    if not m:
        raise ValueError(f"no YYYY-MM-DD in filename: {path}")
    return m.group(1)


def build_bars(zip_paths, buckets_per_day: int = 1000, min_sigma_bars: int = 30,
               dof: float | None = 0.5, vpin_window: int = 50,
               verbose: bool = True) -> pd.DataFrame:
    """Load days in date order and return one bar frame with VPIN columns."""
    paths = sorted(zip_paths, key=day_of)
    if not paths:
        raise ValueError("no input files")

    frames, prev_volume = [], None
    for p in paths:
        df = D.load_trades(p)
        day = day_of(p)
        own_volume = float(df["qty"].sum())
        warmup = prev_volume is None
        bar_volume = (own_volume if warmup else prev_volume) / buckets_per_day

        tick = S.tick_rule(df["price"].to_numpy())
        ids = B.volume_bar_ids(df["qty"].to_numpy(), bar_volume)
        b = B.aggregate(df, ids, tick)
        b["day"] = day
        b["warmup"] = warmup
        b["bar_volume_target"] = bar_volume
        frames.append(b)
        if verbose:
            tag = "  [warmup: self-calibrated, excluded from results]" if warmup else ""
            print(f"  {day}  {len(df):>9,} trades  {len(b):>5} buckets"
                  f"  V={bar_volume:.3f}{tag}")
        prev_volume = own_volume

    out = pd.concat(frames, ignore_index=True)

    # price-change series is continuous across day boundaries (24/7 market)
    out["dp"] = out["p_close"].diff()
    out = out.dropna(subset=["dp"]).reset_index(drop=True)

    out["sigma_trail"] = out["dp"].expanding(min_sigma_bars).std().shift(1)
    ok = np.isfinite(out["sigma_trail"]) & (out["sigma_trail"] > 0)
    bvc = np.full(len(out), np.nan)
    k = ok.to_numpy()
    bvc[k] = S.bvc_buy_fraction(out.loc[ok, "dp"].to_numpy(),
                                out.loc[ok, "sigma_trail"].to_numpy(), dof=dof)
    out["bvc_buy_frac"] = bvc

    out["vpin_true"] = M.vpin(out["true_buy_frac"], vpin_window)
    out["vpin_tick"] = M.vpin(out["tick_buy_frac"], vpin_window)
    out["vpin_bvc"] = M.vpin(out["bvc_buy_frac"], vpin_window)
    out["rv"] = out["dp"].rolling(vpin_window, min_periods=vpin_window).std()
    return out


def analysis_sample(bars: pd.DataFrame) -> pd.DataFrame:
    """Rows safe to report on: past warm-up, with every derived column finite."""
    need = ["vpin_true", "vpin_tick", "vpin_bvc", "rv", "sigma_trail", "bvc_buy_frac"]
    m = ~bars["warmup"] & np.isfinite(bars[need]).all(axis=1)
    return bars.loc[m].reset_index(drop=True)
