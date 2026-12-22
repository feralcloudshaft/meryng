# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""VPIN and the diagnostics for comparing it across sign estimators.

VPIN (Easley, Lopez de Prado, O'Hara) over a rolling window of n equal-volume
buckets:

    VPIN_t = (1/n) * sum_{tau=t-n+1}^{t} |V_tau^B - V_tau^S| / V

Because buy and sell volume exhaust the bucket, |V^B - V^S| / V reduces exactly
to |2f - 1| where f is the bucket's buy-volume fraction. So VPIN is the rolling
mean of the absolute normalised imbalance, and any sign estimator that produces
a buy fraction can be fed straight in.

That reduction matters for interpreting the results: the absolute value is a
NONLINEAR transform, so classification noise does not cancel out under
averaging. An estimator that systematically compresses f toward 0.5 produces a
systematically low VPIN, and one that pushes f toward the extremes produces a
systematically high one -- regardless of how unbiased it looks on f itself.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def order_imbalance(buy_fraction) -> np.ndarray:
    """|V^B - V^S| / V for each bucket, i.e. |2f - 1|. Range [0, 1]."""
    f = np.asarray(buy_fraction, dtype=float)
    if np.nanmin(f) < -1e-9 or np.nanmax(f) > 1 + 1e-9:
        raise ValueError("buy_fraction must lie in [0, 1]")
    return np.abs(2.0 * f - 1.0)


def vpin(buy_fraction, window: int = 50) -> np.ndarray:
    """Rolling-window VPIN. First (window-1) entries are NaN."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    imb = order_imbalance(buy_fraction)
    return pd.Series(imb).rolling(window, min_periods=window).mean().to_numpy()


def tail_agreement(reference, candidate, q: float = 0.95) -> dict:
    """Do two VPIN series raise the same alarms?

    VPIN is used as a warning signal, so agreement in the upper tail matters far
    more than average agreement. Thresholds are full-sample quantiles, which is
    look-ahead in absolute terms but applies identically to both series, so the
    comparison between them is fair.
    """
    a, b = np.asarray(reference, float), np.asarray(candidate, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size == 0:
        return {"n": 0}
    ta, tb = np.quantile(a, q), np.quantile(b, q)
    A, B = a >= ta, b >= tb
    tp = int((A & B).sum())
    return {
        "n": int(a.size),
        "q": q,
        "n_alerts_reference": int(A.sum()),
        "n_alerts_candidate": int(B.sum()),
        "overlap": tp,
        "recall": tp / A.sum() if A.sum() else float("nan"),
        "jaccard": tp / (A | B).sum() if (A | B).any() else float("nan"),
    }
