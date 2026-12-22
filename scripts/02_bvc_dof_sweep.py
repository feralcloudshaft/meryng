#!/usr/bin/env python3
# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""How much of BVC's performance is the Student-t degrees-of-freedom choice?

BVC's dof is a free parameter with no obviously right value, which makes it a
prime candidate for accidental tuning. This sweeps it so the choice is a
reported sensitivity rather than a silent assumption.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import signs as S          # noqa: E402

bars = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "out/bars_2026-09-20.csv")
dp = bars["dp"].to_numpy()
tru = bars["true_buy_frac"].to_numpy()
sigma = float(np.std(dp, ddof=1))

rows = []
for dof in [None, 0.25, 0.5, 1, 2, 3, 5, 10, 30]:
    f = S.bvc_buy_fraction(dp, sigma, dof=dof)
    e = f - tru
    rows.append({
        "dof": "normal" if dof is None else dof,
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "corr": np.corrcoef(f, tru)[0, 1],
    })
rows.append({"dof": "0.5 baseline",
             "MAE": np.mean(np.abs(0.5 - tru)),
             "RMSE": np.sqrt(np.mean((0.5 - tru) ** 2)),
             "corr": np.nan})
rows.append({"dof": "tick rule",
             "MAE": np.mean(np.abs(bars["tick_buy_frac"] - tru)),
             "RMSE": float(np.sqrt(np.mean((bars["tick_buy_frac"] - tru) ** 2))),
             "corr": float(np.corrcoef(bars["tick_buy_frac"], tru)[0, 1])})

out = pd.DataFrame(rows)
best = out.iloc[:9]["MAE"].idxmin()
print("\n--- BVC sensitivity to Student-t dof (full-sample sigma) ---")
print(out.to_string(index=False, formatters={c: "{:.5f}".format for c in ("MAE", "RMSE", "corr")}))
print(f"\n  best BVC dof by MAE: {out.loc[best,'dof']}  (MAE {out.loc[best,'MAE']:.5f})")
naive = out.iloc[-2]["MAE"]; tick = out.iloc[-1]["MAE"]
print(f"  error reduction vs the 0.5 baseline:")
print(f"    best BVC  {(1 - out.loc[best,'MAE']/naive)*100:5.1f}%")
print(f"    tick rule {(1 - tick/naive)*100:5.1f}%")
