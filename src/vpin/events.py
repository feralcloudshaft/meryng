"""Turbulence events and early-warning evaluation.

The famous VPIN result rests on a single episode. With a continuously traded
instrument we can build a SAMPLE of turbulence events instead and ask the same
question with statistics rather than a case study.

Design decisions that must be fixed before results are inspected:

  * an event is a bucket whose FORWARD absolute price move over the next
    `horizon` buckets exceeds the `q`-th quantile of that statistic;
  * every predictor is read at t-1, strictly before the forward window opens,
    so nothing in the event window can leak into its own prediction.

The event threshold is a full-sample quantile, which is look-ahead in absolute
terms. It is applied identically to all predictors, so comparisons BETWEEN them
are fair; the absolute AUC levels are not a live trading claim.

The decisive test is `conditional_auc`. Volatility is autocorrelated, so any
predictor that is a volatility proxy will appear to forecast turbulence. Asking
whether a predictor still separates events WITHIN volatility strata is what
distinguishes real information from a restatement of volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def forward_move(p_close, horizon: int) -> np.ndarray:
    """|P[t+horizon] - P[t]|; NaN for the last `horizon` rows."""
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    p = np.asarray(p_close, dtype=float)
    out = np.full(p.size, np.nan)
    if p.size > horizon:
        out[:-horizon] = np.abs(p[horizon:] - p[:-horizon])
    return out


def label_events(fwd_move, q: float = 0.99) -> np.ndarray:
    """Boolean event labels; NaN forward moves are never events."""
    if not 0 < q < 1:
        raise ValueError(f"q must be in (0,1), got {q}")
    f = np.asarray(fwd_move, dtype=float)
    thr = np.nanquantile(f, q)
    return np.where(np.isfinite(f), f >= thr, False)


def auc(score, label) -> float:
    """P(score[event] > score[non-event]); 0.5 is uninformative."""
    s = np.asarray(score, dtype=float)
    y = np.asarray(label, dtype=bool)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (pos.size * neg.size))


def conditional_auc(score, label, stratifier, n_strata: int = 5) -> pd.DataFrame:
    """AUC within quantile strata of `stratifier`, plus a size-weighted pooled value."""
    d = pd.DataFrame({"s": np.asarray(score, float),
                      "y": np.asarray(label, bool),
                      "z": np.asarray(stratifier, float)}).dropna()
    if d.empty:
        return pd.DataFrame()
    d["stratum"] = pd.qcut(d["z"], n_strata,
                           labels=[f"Q{i}" for i in range(1, n_strata + 1)],
                           duplicates="drop")
    rows = []
    for name, g in d.groupby("stratum", observed=True):
        rows.append({"stratum": str(name), "n": len(g), "events": int(g["y"].sum()),
                     "auc": auc(g["s"], g["y"])})
    tab = pd.DataFrame(rows)
    w = tab.dropna(subset=["auc"])
    pooled = float((w["auc"] * w["n"]).sum() / w["n"].sum()) if len(w) else float("nan")
    tab.attrs["pooled"] = pooled
    return tab


def lead_profile(score, label, lags: int = 12) -> pd.DataFrame:
    """Mean predictor level k buckets before an event, standardised against baseline.

    A genuine early-warning signal should rise as the event approaches. A signal
    that is merely contemporaneous with turbulence will be flat until lag 0.
    """
    s = np.asarray(score, dtype=float)
    y = np.asarray(label, dtype=bool)
    idx = np.flatnonzero(y)
    mu, sd = np.nanmean(s), np.nanstd(s)
    rows = []
    for k in range(lags, -1, -1):
        j = idx - k
        j = j[j >= 0]
        v = s[j]
        v = v[np.isfinite(v)]
        rows.append({"lag": k, "n": v.size,
                     "mean": float(np.mean(v)) if v.size else np.nan,
                     "z_vs_baseline": float((np.mean(v) - mu) / sd) if v.size and sd else np.nan})
    return pd.DataFrame(rows)
