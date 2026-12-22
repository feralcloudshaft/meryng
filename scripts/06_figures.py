#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Build the report figures from one or more days of trade data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import metrics as M, pipeline as P, signs as S, viz as V   # noqa: E402
import matplotlib.pyplot as plt                                      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("zip_paths", nargs="+")
ap.add_argument("--buckets-per-day", type=int, default=1000)
ap.add_argument("--window", type=int, default=50)
ap.add_argument("--outdir", default="out/figures")
a = ap.parse_args()

V.use_style()
out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

bars = P.build_bars(a.zip_paths, buckets_per_day=a.buckets_per_day, vpin_window=a.window)
if bars["warmup"].all():
    bars = bars.assign(warmup=False)
d = P.analysis_sample(bars)
print(f"  {len(d)} buckets over {d['day'].nunique()} day(s)")

# ---------------------------------------------------- fig 1: classification error
vol = d["dp"].abs().rolling(20).mean().shift(1)
m = np.isfinite(vol)
q = pd.qcut(vol[m], 5, labels=[f"Q{i}" for i in range(1, 6)])
g = pd.DataFrame({
    "q": q.to_numpy(),
    "tick": np.abs(d.loc[m, "tick_buy_frac"] - d.loc[m, "true_buy_frac"]),
    "bvc": np.abs(d.loc[m, "bvc_buy_frac"] - d.loc[m, "true_buy_frac"]),
}).groupby("q", observed=True).mean()

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharex=True)
for ax, col, colour, name in ((axes[0], "tick", V.TICK, "Tick rule"),
                              (axes[1], "bvc", V.BVC, "BVC")):
    b = ax.bar(g.index.astype(str), g[col], color=colour, width=0.62)
    ax.bar_label(b, fmt="%.3f", padding=2, fontsize=7.5, color=V.INK_2)
    ax.set_title(name, fontsize=9.5, loc="left")
    ax.set_ylim(0, g[col].max() * 1.28)
    ax.set_xlabel("trailing volatility quintile")
axes[0].set_ylabel("mean |error| in bucket buy fraction")
axes[1].set_xlabel("trailing volatility quintile")
fig.suptitle("Classification error by trailing volatility  (note the differing y scales)",
             fontsize=10, x=0.01, ha="left")
print(V.finish(fig, out / "fig1_classification_error.png"))

# ---------------------------------------------------- fig 2: the separation
fig, ax = plt.subplots(figsize=(4.6, 3.8))
sc = ax.scatter(d["vpin_true"], d["vpin_bvc"], c=d["rv"], cmap=V.SEQ,
                s=9, linewidths=0.3, edgecolors=V.SURFACE)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label("realized volatility", color=V.INK_2, fontsize=8)
cb.outline.set_visible(False)
r = np.corrcoef(d["vpin_true"], d["vpin_bvc"])[0, 1]
ax.set_xlabel("VPIN (true signs)"); ax.set_ylabel("VPIN (BVC)")
ax.set_title(f"The two disagree: r = {r:+.2f}\ncolour shows VPIN(BVC) is tracking volatility",
             fontsize=9.5, loc="left")
ax.grid(axis="both")
print(V.finish(fig, out / "fig2_vpin_separation.png"))

# ---------------------------------------------------- fig 3: series, stacked panels
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True,
                               height_ratios=[2, 1])
x = np.arange(len(d))
series = (("vpin_true", V.TRUE, "VPIN (true signs)"),
          ("vpin_tick", V.TICK, "VPIN (tick rule)"),
          ("vpin_bvc", V.BVC, "VPIN (BVC)"))
for col, colour, name in series:
    ax1.plot(x, d[col], color=colour, label=name, linewidth=1.6)
# direct labels (the relief for aqua's sub-3:1 contrast), de-collided: the true
# and tick series end within 0.001 of each other and overprinted.
ends = sorted(((d[c].iloc[-1], col, nm) for c, col, nm in series), key=lambda t: t[0])
gap, prev = 0.016, -1e9
for val, colour, name in ends:
    y = max(val, prev + gap); prev = y
    ax1.annotate(name, (x[-1], y), xytext=(5, 0), textcoords="offset points",
                 color=colour, fontsize=7.5, va="center")
ax1.set_ylabel("VPIN"); ax1.legend(loc="upper left", ncols=3)
ax1.set_xlim(0, len(d) * 1.17)
ax2.plot(x, d["rv"], color=V.BASE, linewidth=1.4)
ax2.set_ylabel("realized vol"); ax2.set_xlabel("volume bucket")
ax2.set_xlim(0, len(d) * 1.17)
fig.suptitle("VPIN(BVC) moves with volatility; VPIN on true signs does not",
             fontsize=10, x=0.01, ha="left")
print(V.finish(fig, out / "fig3_vpin_series.png"))

# ---------------------------------------------------- fig 4: dof robustness
dp = d["dp"].to_numpy(); sig = d["sigma_trail"].to_numpy()
dofs, corr_true, sp_vol = [], [], []
for dof in [None, 0.25, 0.5, 1, 2, 3, 5, 10, 30]:
    f = S.bvc_buy_fraction(dp, sig, dof=dof)
    v = M.vpin(pd.Series(f), a.window)
    k = np.isfinite(v)
    dofs.append("normal" if dof is None else str(dof))
    corr_true.append(np.corrcoef(v[k], d["vpin_true"][k])[0, 1])
    sp_vol.append(stats.spearmanr(v[k], d["rv"][k]).statistic)

fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.axhline(0, color=V.AXIS, linewidth=1)
ax.plot(dofs, sp_vol, color=V.BVC, marker="o", label="vs realized volatility")
ax.plot(dofs, corr_true, color=V.TRUE, marker="o", label="vs VPIN(true signs)")
ax.annotate("vs realized volatility", (2, sp_vol[2]), xytext=(0, -16),
            textcoords="offset points", color=V.BVC, fontsize=8, ha="center")
ax.annotate("vs VPIN(true signs)", (2, corr_true[2]), xytext=(0, -18),
            textcoords="offset points", color=V.TRUE, fontsize=8, ha="center")
ax.set_ylim(-1, 1); ax.set_xlabel("BVC Student-t degrees of freedom")
ax.set_ylabel("correlation")
ax.set_title("VPIN(BVC) tracks volatility at every dof, and never tracks the truth",
             fontsize=9.5, loc="left")
print(V.finish(fig, out / "fig4_dof_robustness.png"))
