#!/usr/bin/env python3
"""Does the 'VPIN(BVC) is a volatility proxy' result survive the dof choice?

dof controls how hard BVC pushes its output away from 0.5. A very fat-tailed t
compresses everything toward 0.5; the normal spreads it out. If the volatility
coupling only appears at one dof it is an artefact of that choice, so it is
swept before the result is believed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import bars as B, data as D, metrics as M, signs as S      # noqa: E402

MIN_SIGMA_BARS, WINDOW, BARS_PER_DAY = 30, 50, 1000

df = D.load_trades(sys.argv[1])
tick = S.tick_rule(df["price"].to_numpy())
ids = B.volume_bar_ids(df["qty"].to_numpy(), float(df["qty"].sum()) / BARS_PER_DAY)
bars = B.aggregate(df, ids, tick).dropna(subset=["dp"]).reset_index(drop=True)

dp = bars["dp"].to_numpy()
sig = bars["dp"].expanding(MIN_SIGMA_BARS).std().shift(1).to_numpy()
ok = np.isfinite(sig) & (sig > 0)

v_true = M.vpin(bars["true_buy_frac"], WINDOW)
v_tick = M.vpin(bars["tick_buy_frac"], WINDOW)
vol = bars["dp"].rolling(WINDOW, min_periods=WINDOW).std().to_numpy()

rows = []
for dof in [None, 0.25, 0.5, 1, 2, 3, 5, 10, 30]:
    f = np.full_like(dp, np.nan)
    f[ok] = [S.bvc_buy_fraction(np.array([d]), s, dof=dof)[0] for d, s in zip(dp[ok], sig[ok])]
    v = M.vpin(pd.Series(f), WINDOW)
    m = np.isfinite(v) & np.isfinite(v_true) & np.isfinite(vol)
    rows.append({
        "dof": "normal" if dof is None else dof,
        "mean_VPIN": np.mean(v[m]),
        "corr_vs_VPINtrue": np.corrcoef(v[m], v_true[m])[0, 1],
        "spearman_vs_vol": stats.spearmanr(v[m], vol[m]).statistic,
        "R2_vs_vol": np.corrcoef(v[m], vol[m])[0, 1] ** 2,
        "tail_recall_95": M.tail_agreement(v_true, v, 0.95)["recall"],
    })

m = np.isfinite(v_true) & np.isfinite(vol)
ref = [
    {"dof": "-- VPIN(true) --", "mean_VPIN": np.mean(v_true[m]), "corr_vs_VPINtrue": 1.0,
     "spearman_vs_vol": stats.spearmanr(v_true[m], vol[m]).statistic,
     "R2_vs_vol": np.corrcoef(v_true[m], vol[m])[0, 1] ** 2, "tail_recall_95": 1.0},
    {"dof": "-- VPIN(tick) --", "mean_VPIN": np.mean(v_tick[m]),
     "corr_vs_VPINtrue": np.corrcoef(v_tick[m], v_true[m])[0, 1],
     "spearman_vs_vol": stats.spearmanr(v_tick[m], vol[m]).statistic,
     "R2_vs_vol": np.corrcoef(v_tick[m], vol[m])[0, 1] ** 2,
     "tail_recall_95": M.tail_agreement(v_true, v_tick, 0.95)["recall"]},
]
out = pd.DataFrame(rows + ref)
print("\n--- VPIN(BVC) across dof, vs truth and vs volatility ---")
print(out.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
