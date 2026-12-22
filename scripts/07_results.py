#!/usr/bin/env python3
# free signals: https://194-242-56-10.sslip.io/m/gh
"""Canonical results run. Everything the report quotes comes from this script.

Writes out/bars_full.csv and out/results.json so the report and the figures are
generated from one pass, not from numbers retyped by hand.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import events as E, metrics as M, pipeline as P, signs as S   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("zip_paths", nargs="+")
ap.add_argument("--buckets-per-day", type=int, default=1000)
ap.add_argument("--window", type=int, default=50)
ap.add_argument("--dof", type=float, default=0.5)
ap.add_argument("--horizon", type=int, default=10)
ap.add_argument("--q", type=float, default=0.99)
a = ap.parse_args()

t0 = time.time()
bars = P.build_bars(a.zip_paths, buckets_per_day=a.buckets_per_day,
                    dof=a.dof, vpin_window=a.window, verbose=False)
d = P.analysis_sample(bars)
R = {"config": vars(a) | {"n_days_input": len(a.zip_paths)},
     "sample": {"buckets": len(d), "days": int(d["day"].nunique()),
                "first_day": d["day"].min(), "last_day": d["day"].max(),
                "trades_total": None,
                "build_seconds": round(time.time() - t0, 1)}}
print(f"built {len(bars)} bars, analysis sample {len(d)} over "
      f"{d['day'].nunique()} days in {time.time()-t0:.0f}s")

# ---------------- Leg 1: classification error
tru = d["true_buy_frac"].to_numpy()
leg1 = []
for name, col in (("tick rule", "tick_buy_frac"), ("BVC", "bvc_buy_frac")):
    e = d[col].to_numpy() - tru
    leg1.append({"estimator": name, "MAE": float(np.mean(np.abs(e))),
                 "RMSE": float(np.sqrt(np.mean(e**2))), "bias": float(np.mean(e)),
                 "corr": float(np.corrcoef(d[col], tru)[0, 1])})
e0 = 0.5 - tru
leg1.append({"estimator": "naive 0.5", "MAE": float(np.mean(np.abs(e0))),
             "RMSE": float(np.sqrt(np.mean(e0**2))), "bias": float(np.mean(e0)),
             "corr": float("nan")})
R["leg1_error"] = leg1
print("\n--- Leg 1: bucket buy-fraction error ---")
print(pd.DataFrame(leg1).to_string(index=False, float_format=lambda x: f"{x:.5f}"))

vol = d["dp"].abs().rolling(20).mean().shift(1)
m = np.isfinite(vol)
qq = pd.qcut(vol[m], 5, labels=[f"Q{i}" for i in range(1, 6)])
g = pd.DataFrame({"q": qq.to_numpy(),
                  "tick_MAE": np.abs(d.loc[m, "tick_buy_frac"] - d.loc[m, "true_buy_frac"]),
                  "bvc_MAE": np.abs(d.loc[m, "bvc_buy_frac"] - d.loc[m, "true_buy_frac"]),
                  "vol": vol[m]}).groupby("q", observed=True).mean()
R["leg1_by_vol_quintile"] = g.reset_index().to_dict("records")
print("\n--- Leg 1: error by trailing-volatility quintile ---")
print(g.to_string(float_format=lambda x: f"{x:.5f}"))

# ---------------- Leg 2: VPIN
mm = np.isfinite(d[["vpin_true", "vpin_tick", "vpin_bvc", "rv"]]).all(axis=1).to_numpy()
vt, vk, vb, rv = (d[c].to_numpy()[mm] for c in ("vpin_true", "vpin_tick", "vpin_bvc", "rv"))
leg2 = []
for name, v in (("VPIN(true signs)", vt), ("VPIN(tick rule)", vk), ("VPIN(BVC)", vb)):
    leg2.append({"series": name, "mean": float(v.mean()), "sd": float(v.std()),
                 "corr_vs_true": float(np.corrcoef(v, vt)[0, 1]),
                 "R2_vs_vol": float(np.corrcoef(v, rv)[0, 1] ** 2),
                 "spearman_vs_vol": float(stats.spearmanr(v, rv).statistic),
                 "tail_recall_95": M.tail_agreement(vt, v, 0.95)["recall"]})
R["leg2_vpin"] = leg2
print("\n--- Leg 2: VPIN by sign source ---")
print(pd.DataFrame(leg2).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---------------- Leg 3a: event study
fwd = E.forward_move(d["p_close"], a.horizon)
y = E.label_events(fwd, a.q)
rv_lag = d["rv"].shift(1).to_numpy()
ev = []
for name, col in (("VPIN(true signs)", "vpin_true"), ("VPIN(tick rule)", "vpin_tick"),
                  ("VPIN(BVC)", "vpin_bvc"), ("realized vol [baseline]", "rv")):
    s = d[col].shift(1).to_numpy()
    tab = E.conditional_auc(s, y, rv_lag, n_strata=5)
    ev.append({"predictor": name, "raw_AUC": E.auc(s, y),
               "conditional_AUC": tab.attrs.get("pooled", float("nan"))})
R["leg3a_events"] = {"n_events": int(y.sum()), "n_obs": int(np.isfinite(fwd).sum()),
                     "results": ev}
print(f"\n--- Leg 3a: turbulence events (H={a.horizon}, q={a.q}): "
      f"{int(y.sum())} events of {int(np.isfinite(fwd).sum())} ---")
print(pd.DataFrame(ev).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

d.to_csv("out/bars_full.csv", index=False)
Path("out/results.json").write_text(json.dumps(R, indent=2, default=str))
print(f"\nwrote out/bars_full.csv and out/results.json  ({time.time()-t0:.0f}s total)")
