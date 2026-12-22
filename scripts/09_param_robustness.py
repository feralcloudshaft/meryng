#!/usr/bin/env python3
"""Do the Leg 2 findings survive the two parameters we chose arbitrarily?

Bucket count per day and the VPIN window length were set to 1000 and 50. The
conventional parameterisation in the literature is 50 buckets/day with a 50-bucket
window, so that setting is included explicitly -- a result that only holds at our
choice and not at the standard one would be an artefact.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpin import metrics as M, pipeline as P      # noqa: E402

zips = sorted(Path("trades").glob("*.zip"))
rows = []
for bpd in (int(sys.argv[1]) if len(sys.argv) > 1 else 1000,):
    bars = P.build_bars(zips, buckets_per_day=bpd, verbose=False)
    d = P.analysis_sample(bars)
    for win in (10, 25, 50, 100, 200):
        if win >= len(d) // 4:
            continue
        vt = M.vpin(d["true_buy_frac"], win)
        vb = M.vpin(d["bvc_buy_frac"], win)
        vk = M.vpin(d["tick_buy_frac"], win)
        rv = d["dp"].rolling(win, min_periods=win).std().to_numpy()
        m = np.isfinite(vt) & np.isfinite(vb) & np.isfinite(rv)
        rows.append({
            "buckets/day": bpd, "window": win, "n": int(m.sum()),
            "corr(BVC,true)": np.corrcoef(vb[m], vt[m])[0, 1],
            "corr(tick,true)": np.corrcoef(vk[m], vt[m])[0, 1],
            "spear(BVC,vol)": stats.spearmanr(vb[m], rv[m]).statistic,
            "spear(true,vol)": stats.spearmanr(vt[m], rv[m]).statistic,
            "tail_recall(BVC)": M.tail_agreement(vt, vb, 0.95)["recall"],
        })
out = pd.DataFrame(rows)
print(out.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
Path(f"out/robust_{rows[0]['buckets/day']}.json").write_text(out.to_json(orient="records", indent=2))
