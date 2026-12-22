#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
"""Leg 2: does trade-classification error propagate into VPIN?

Computes VPIN three ways on identical buckets -- from the exchange's true
aggressor side, from the tick rule, and from BVC (which is what VPIN actually
uses) -- and asks three questions:

  1. How far apart are the levels and the dynamics?
  2. Do they raise the same alarms in the upper tail, which is the only region
     VPIN is ever used in?
  3. THE KEY TEST: how strongly is each tied to realized volatility?

Question 3 is the one that speaks to the published dispute. The standing
critique is that VPIN adds nothing beyond volatility. If VPIN-on-BVC tracks
volatility far more tightly than VPIN-on-truth does, the critique is right for a
specific and previously unmeasurable reason: BVC's only input is the price
change, so running VPIN on it makes the metric a transformed volatility measure
by construction, independent of any calibration choice.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import bars as B, data as D, metrics as M, signs as S      # noqa: E402

MIN_SIGMA_BARS = 30


def r2(y, x):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1] ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip_paths", nargs="+")
    ap.add_argument("--bars-per-day", type=int, default=1000)
    ap.add_argument("--window", type=int, default=50, help="buckets in the VPIN window")
    ap.add_argument("--dof", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    frames = []
    for p in a.zip_paths:
        df = D.load_trades(p)
        tick = S.tick_rule(df["price"].to_numpy())
        bar_volume = float(df["qty"].sum()) / a.bars_per_day
        ids = B.volume_bar_ids(df["qty"].to_numpy(), bar_volume)
        b = B.aggregate(df, ids, tick).dropna(subset=["dp"])
        b["day"] = Path(p).stem.split("-", 2)[-1]
        frames.append(b)
        print(f"  loaded {Path(p).name}: {len(df):,} trades -> {len(b)} buckets")
    bars = pd.concat(frames, ignore_index=True)

    dp = bars["dp"].to_numpy()
    sigma_trail = bars["dp"].expanding(MIN_SIGMA_BARS).std().shift(1).to_numpy()
    dof = a.dof if a.dof > 0 else None
    bvc = np.full_like(dp, np.nan)
    ok = np.isfinite(sigma_trail) & (sigma_trail > 0)
    bvc[ok] = [S.bvc_buy_fraction(np.array([d]), s, dof=dof)[0]
               for d, s in zip(dp[ok], sigma_trail[ok])]
    bars["bvc_buy_frac"] = bvc

    v_true = M.vpin(bars["true_buy_frac"], a.window)
    v_tick = M.vpin(bars["tick_buy_frac"], a.window)
    # NaN, not 0.5: a filled warm-up value would drag the first window of
    # VPIN(BVC) down and look like a real level difference.
    v_bvc = M.vpin(pd.Series(bvc), a.window)
    # same-window realized volatility, identically aligned
    vol = bars["dp"].rolling(a.window, min_periods=a.window).std().to_numpy()

    m = np.isfinite(v_true) & np.isfinite(v_bvc) & np.isfinite(vol) & np.isfinite(sigma_trail)
    print(f"\n=== VPIN comparison ===")
    print(f"  buckets {len(bars)}   window {a.window}   usable VPIN obs {int(m.sum())}")

    print("\n--- level ---")
    lv = pd.DataFrame({
        "series": ["VPIN(true signs)", "VPIN(tick rule)", "VPIN(BVC)"],
        "mean": [np.nanmean(v_true[m]), np.nanmean(v_tick[m]), np.nanmean(v_bvc[m])],
        "sd": [np.nanstd(v_true[m]), np.nanstd(v_tick[m]), np.nanstd(v_bvc[m])],
        "p05": [np.nanquantile(x[m], .05) for x in (v_true, v_tick, v_bvc)],
        "p95": [np.nanquantile(x[m], .95) for x in (v_true, v_tick, v_bvc)],
    })
    print(lv.to_string(index=False, float_format=lambda x: f"{x:.5f}"))

    print("\n--- agreement with VPIN(true signs) ---")
    for nm, s in (("tick rule", v_tick), ("BVC", v_bvc)):
        pear = np.corrcoef(v_true[m], s[m])[0, 1]
        spear = stats.spearmanr(v_true[m], s[m]).statistic
        print(f"  {nm:10}  pearson {pear:7.4f}   spearman {spear:7.4f}"
              f"   mean err {np.mean(s[m]-v_true[m]):+.5f}")

    print("\n--- alarm agreement in the upper tail ---")
    for nm, s in (("tick rule", v_tick), ("BVC", v_bvc)):
        for q in (0.90, 0.95, 0.99):
            r = M.tail_agreement(v_true, s, q=q)
            print(f"  {nm:10} q={q:.2f}  recall {r['recall']:.3f}"
                  f"  jaccard {r['jaccard']:.3f}  ({r['overlap']}/{r['n_alerts_reference']})")

    print("\n--- KEY TEST: how much of each VPIN is just volatility? ---")
    for nm, s in (("VPIN(true signs)", v_true), ("VPIN(tick rule)", v_tick),
                  ("VPIN(BVC)", v_bvc)):
        rr = r2(s[m], vol[m])
        sp = stats.spearmanr(s[m], vol[m]).statistic
        print(f"  {nm:18}  R^2 vs realized vol {rr:.4f}   spearman {sp:+.4f}")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        bars.assign(vpin_true=v_true, vpin_tick=v_tick, vpin_bvc=v_bvc,
                    rv=vol).to_csv(a.out, index=False)
        print(f"\nwritten to {a.out}")


if __name__ == "__main__":
    main()
