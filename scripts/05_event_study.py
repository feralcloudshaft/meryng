#!/usr/bin/env python3
"""Leg 3a: does VPIN warn of turbulence, or merely restate volatility?

The original VPIN claim rests on one episode. Here we build a sample of
turbulence events and ask the question with statistics.

PRE-REGISTERED before any result was inspected:
  * event      = bucket whose forward |price move| over H buckets is in the top
                 (1-q) tail; defaults H=10, q=0.99
  * predictors = read at t-1, strictly before the forward window opens
  * headline   = AUC conditional on realized-volatility quintile, NOT raw AUC

The conditional test is the whole point. Volatility is autocorrelated, so any
volatility proxy will appear to forecast turbulence. Only a predictor that still
separates events WITHIN volatility strata is carrying information of its own.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import events as E, pipeline as P          # noqa: E402

PREDICTORS = [("VPIN(true signs)", "vpin_true"), ("VPIN(tick rule)", "vpin_tick"),
              ("VPIN(BVC)", "vpin_bvc"), ("realized vol [baseline]", "rv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip_paths", nargs="+")
    ap.add_argument("--buckets-per-day", type=int, default=1000)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--q", type=float, default=0.99)
    ap.add_argument("--dof", type=float, default=0.5)
    a = ap.parse_args()

    print("=== building bars ===")
    bars = P.build_bars(a.zip_paths, buckets_per_day=a.buckets_per_day,
                        dof=a.dof if a.dof > 0 else None, vpin_window=a.window)
    if bars["warmup"].all():
        print("\n  !! single day: no prior day to calibrate bucket volume, so this\n"
              "     run is self-calibrated. Fine for development, NOT for results.")
        bars = bars.assign(warmup=False)
    d = P.analysis_sample(bars)
    print(f"\n  analysis sample: {len(d)} buckets over {d['day'].nunique()} day(s)")

    fwd = E.forward_move(d["p_close"], a.horizon)
    y = E.label_events(fwd, a.q)
    print(f"  events: {int(y.sum())} of {int(np.isfinite(fwd).sum())} "
          f"(H={a.horizon} buckets, q={a.q})")
    if y.sum() < 10:
        print("  !! too few events for stable AUC -- widen q or add days")

    lag = {name: d[col].shift(1).to_numpy() for name, col in PREDICTORS}
    rv_lag = d["rv"].shift(1).to_numpy()

    print("\n--- raw AUC (uncorrected: a volatility proxy scores well here) ---")
    raw = pd.DataFrame([{"predictor": n, "AUC": E.auc(lag[n], y)} for n, _ in PREDICTORS])
    print(raw.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- HEADLINE: AUC conditional on realized-volatility quintile ---")
    rows = []
    for n, _ in PREDICTORS:
        tab = E.conditional_auc(lag[n], y, rv_lag, n_strata=5)
        rows.append({"predictor": n, "pooled_conditional_AUC": tab.attrs.get("pooled", np.nan),
                     "strata_with_events": int((tab["events"] > 0).sum()) if len(tab) else 0})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("  0.50 = knows nothing beyond volatility.")

    print("\n--- lead profile: predictor level (z vs baseline) before events ---")
    prof = pd.DataFrame({"lag": E.lead_profile(lag["VPIN(true signs)"], y)["lag"]})
    for n, _ in PREDICTORS:
        prof[n] = E.lead_profile(lag[n], y)["z_vs_baseline"]
    print(prof.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    print("\n--- sensitivity to the event definition ---")
    sens = []
    for H in (5, 10, 20):
        for q in (0.95, 0.99):
            f2 = E.forward_move(d["p_close"], H)
            y2 = E.label_events(f2, q)
            row = {"H": H, "q": q, "events": int(y2.sum())}
            for n, _ in PREDICTORS:
                t = E.conditional_auc(lag[n], y2, rv_lag, n_strata=5)
                row[n] = t.attrs.get("pooled", np.nan)
            sens.append(row)
    print(pd.DataFrame(sens).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
