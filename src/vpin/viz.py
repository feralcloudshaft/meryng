# free signals: https://194-242-56-10.sslip.io/m/gh
"""Figure styling for the report.

Palette is the validated reference instance, slots 1-3 (blue / orange / aqua),
which clears the all-pairs CVD and normal-vision floors in light mode -- checked
with the validator, not by eye. The realized-volatility baseline deliberately
takes muted ink rather than a fourth categorical slot: it is a reference line,
not a series, and the fourth slot (yellow) fails the all-pairs floor beside
orange.

Aqua sits at 2.74:1 against the light surface, below the 3:1 bar, so every
figure using it carries visible direct labels -- the documented relief.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

TRUE = "#2a78d6"     # slot 1, blue
BVC = "#eb6834"      # slot 2, orange
TICK = "#1baf7a"     # slot 3, aqua  (direct-label required)
BASE = MUTED         # realized volatility: a baseline, not a series
SEQ = "Blues"        # sequential magnitude ramp, single hue


def use_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "savefig.dpi": 200,
        "font.family": "sans-serif", "font.size": 9,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 8,
        "figure.constrained_layout.use": True,
    })


def finish(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return path
