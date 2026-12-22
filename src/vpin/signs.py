# free signals: https://194-242-56-10.sslip.io/m/gh
"""Trade-sign estimators, and the exact-vs-estimated comparison they exist for.

Two estimators, deliberately different in kind:

  tick_rule  -- classifies each trade individually from the price path.
  bvc        -- does NOT classify trades. It splits a BAR's total volume into
                buy and sell fractions using the standardised price change over
                that bar. This is the estimator VPIN actually uses.

Because they operate at different granularities, a fair comparison happens at
BAR level: aggregate the tick rule's per-trade signs into a bar buy-volume
fraction and compare that against BVC's fraction and against the truth.
"""

from __future__ import annotations

import math

import numpy as np

try:                                            # optional, only for Student-t BVC
    from scipy.special import ndtr as _ndtr
    from scipy.stats import t as _student_t
    HAVE_SCIPY = True
except ImportError:                             # pragma: no cover
    HAVE_SCIPY = False

    def _ndtr(z):                               # normal CDF without scipy
        z = np.asarray(z, dtype=float)
        return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def tick_rule(price: np.ndarray) -> np.ndarray:
    """Classic tick test: uptick -> +1, downtick -> -1, zero tick -> carry forward.

    Leading flat trades (before the first price move) are back-filled from the
    first non-zero tick rather than defaulted to +1, which would inject a
    directional bias at the start of every bar series.
    """
    price = np.asarray(price, dtype=float)
    if price.size == 0:
        return np.empty(0, dtype=np.int8)

    d = np.sign(np.diff(price, prepend=price[0])).astype(np.int8)
    nz = d != 0
    if not nz.any():
        return np.zeros(price.size, dtype=np.int8)   # no information in the path

    idx = np.where(nz, np.arange(d.size), -1)
    idx = np.maximum.accumulate(idx)
    first = int(np.argmax(nz))
    idx[:first] = first                              # back-fill the leading run
    return d[idx]


def bvc_buy_fraction(bar_price_change: np.ndarray, sigma,
                     dof: float | None = None) -> np.ndarray:
    """Bulk Volume Classification: fraction of a bar's volume deemed buy-initiated.

    dof=None uses the normal CDF; a float uses Student-t with that many degrees
    of freedom, as in the original formulation. sigma is the standard deviation
    of bar price changes -- a scalar, or an array of the same length for a
    trailing estimate, which is what the final study uses: a full-sample sigma
    would take information from the future.
    """
    sig = np.asarray(sigma, dtype=float)
    if np.any(~np.isfinite(sig)) or np.any(sig <= 0):
        raise ValueError("sigma must be positive and finite (scalar or array)")
    z = np.asarray(bar_price_change, dtype=float) / sig
    if dof is None:
        return np.asarray(_ndtr(z), dtype=float)
    if not HAVE_SCIPY:
        raise RuntimeError("Student-t BVC requires scipy; pass dof=None for normal")
    return _student_t.cdf(z, df=dof)


def agreement(est_sign: np.ndarray, true_sign: np.ndarray) -> dict:
    """Per-trade classification accuracy, overall and by true side."""
    est = np.asarray(est_sign)
    tru = np.asarray(true_sign)
    if est.shape != tru.shape:
        raise ValueError(f"shape mismatch {est.shape} vs {tru.shape}")
    ok = est == tru
    buy, sell = tru == 1, tru == -1
    return {
        "n": int(tru.size),
        "accuracy": float(ok.mean()),
        "accuracy_on_buys": float(ok[buy].mean()) if buy.any() else float("nan"),
        "accuracy_on_sells": float(ok[sell].mean()) if sell.any() else float("nan"),
        # >0 means the estimator over-reports buying relative to truth
        "signed_bias": float(est.mean() - tru.mean()),
    }
