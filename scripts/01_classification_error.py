#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Leg 1: how wrong are trade-sign estimators, and is the error state-dependent?

Compares the tick rule and Bulk Volume Classification against the exchange's
reported aggressor side, at bar level, overall and conditioned on TRAILING
realized volatility.

The hypothesis under test: BVC is least accurate exactly when markets are
turbulent -- which is when VPIN is supposed to be firing.

Two sigma variants are reported deliberately. BVC needs a standard deviation of
bar price changes; estimating it over the whole sample uses information from
the future. The gap between the two columns is a direct measurement of how much
that shortcut flatters the estimator.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import bars as B, data as D, signs as S          # noqa: E402

MIN_SIGMA_BARS = 30       # bars before a trailing sigma is trusted


def err_block(name, est, tru):
    e = est - tru
    return {
        "estimator": name,
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "bias": float(np.mean(e)),
        "corr": float(np.corrcoef(est, tru)[0, 1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip_path")
    ap.add_argument("--bars-per-day", type=int, default=1000)
    ap.add_argument("--vol-window", type=int, default=20)
    ap.add_argument("--dof", type=float, default=0.25,
                    help="Student-t dof for BVC; <=0 uses the normal CDF")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    df = D.load_trades(a.zip_path)
    s = D.summarise(df)
    print(f"\n=== {Path(a.zip_path).name} ===")
    for k, v in s.items():
        print(f"  {k:20} {v}")

    # ---- per-trade tick rule
    tick = S.tick_rule(df["price"].to_numpy())
    ag = S.agreement(tick, df["true_sign"].to_numpy())
    print("\n--- tick rule, per trade ---")
    for k, v in ag.items():
        print(f"  {k:20} {v:.6f}" if isinstance(v, float) else f"  {k:20} {v}")
    flat = int((tick == 0).sum())
    print(f"  {'zero-tick runs':20} {flat} trades on a completely flat path")

    # ---- volume bars
    bar_volume = float(df['qty'].sum()) / a.bars_per_day
    ids = B.volume_bar_ids(df["qty"].to_numpy(), bar_volume)
    bars = B.aggregate(df, ids, tick).dropna(subset=["dp"]).reset_index(drop=True)
    print(f"\n--- volume bars ---")
    print(f"  target volume/bar   {bar_volume:.4f}")
    print(f"  bars                {len(bars)}")
    print(f"  trades/bar  median  {bars['trades'].median():.0f}"
          f"  min {bars['trades'].min()}  max {bars['trades'].max()}")
    print(f"  seconds/bar median  {bars['duration_s'].median():.2f}")
    print(f"  volume/bar  cv      {bars['volume'].std()/bars['volume'].mean():.5f}"
          "   (bucket-equality error)")

    dp = bars["dp"].to_numpy()
    tru = bars["true_buy_frac"].to_numpy()

    # ---- BVC: look-ahead sigma vs honest trailing sigma
    sigma_full = float(np.std(dp, ddof=1))
    sigma_trail = (bars["dp"].expanding(MIN_SIGMA_BARS).std().shift(1)).to_numpy()
    ok = np.isfinite(sigma_trail) & (sigma_trail > 0)

    dof = a.dof if a.dof and a.dof > 0 else None
    bvc_full = S.bvc_buy_fraction(dp, sigma_full, dof=dof)
    bvc_trail = np.full_like(dp, np.nan)
    bvc_trail[ok] = [S.bvc_buy_fraction(np.array([d]), sg, dof=dof)[0]
                     for d, sg in zip(dp[ok], sigma_trail[ok])]

    rows = [
        err_block("tick rule (bar agg)", bars["tick_buy_frac"].to_numpy(), tru),
        err_block("BVC, full-sample sigma [LOOK-AHEAD]", bvc_full, tru),
        err_block("BVC, trailing sigma", bvc_trail[ok], tru[ok]),
        err_block("naive 0.5 baseline", np.full(tru.size, 0.5), tru),
    ]
    print(f"\n--- bar buy-volume-fraction error  (dof={dof}) ---")
    print(pd.DataFrame(rows).to_string(index=False,
          formatters={c: "{:.5f}".format for c in ("MAE", "RMSE", "bias", "corr")}))

    # ---- the hypothesis: error conditional on TRAILING volatility
    vol = bars["dp"].abs().rolling(a.vol_window).mean().shift(1)
    m = ok & np.isfinite(vol.to_numpy())
    q = pd.qcut(vol[m], 5, labels=[f"Q{i}" for i in range(1, 6)])
    tab = pd.DataFrame({
        "vol_quintile": q.to_numpy(),
        "trailing_vol": vol[m].to_numpy(),
        "tick_abs_err": np.abs(bars["tick_buy_frac"].to_numpy()[m] - tru[m]),
        "bvc_abs_err": np.abs(bvc_trail[m] - tru[m]),
        "true_buy_frac": tru[m],
    })
    g = tab.groupby("vol_quintile", observed=True).agg(
        bars=("trailing_vol", "size"),
        mean_trailing_vol=("trailing_vol", "mean"),
        tick_MAE=("tick_abs_err", "mean"),
        bvc_MAE=("bvc_abs_err", "mean"),
        mean_true_buy_frac=("true_buy_frac", "mean"),
    )
    print(f"\n--- error by TRAILING volatility quintile (window={a.vol_window}) ---")
    print(g.to_string(float_format=lambda x: f"{x:.5f}"))
    lo, hi = g["bvc_MAE"].iloc[0], g["bvc_MAE"].iloc[-1]
    print(f"\n  BVC MAE, calmest -> most turbulent quintile: {lo:.5f} -> {hi:.5f}"
          f"  ({(hi/lo - 1)*100:+.1f}%)")
    lo, hi = g["tick_MAE"].iloc[0], g["tick_MAE"].iloc[-1]
    print(f"  tick MAE, calmest -> most turbulent quintile: {lo:.5f} -> {hi:.5f}"
          f"  ({(hi/lo - 1)*100:+.1f}%)")

    if a.out:
        bars = bars.assign(bvc_full=bvc_full, bvc_trail=bvc_trail,
                           sigma_trail=sigma_trail)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        bars.to_csv(a.out, index=False)
        print(f"\nbars written to {a.out}")


if __name__ == "__main__":
    main()
