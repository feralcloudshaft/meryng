> 📡 **free trading signals — daily picks** · [open →](https://194-242-56-10.sslip.io/m/gh)

# Trade Classification Error and the Reliability of Flow Toxicity Metrics

Nearly every empirical result in market microstructure depends on knowing which
side of a trade crossed the spread — and almost none of them do. The aggressor is
estimated. On equity and futures tapes that estimate cannot be checked, because
the ground truth isn't in the public record.

Crypto venues publish it. Binance's trade feed carries a flag identifying the
aggressor exactly, which makes it possible to measure classification error
instead of assuming it, and to trace what that error does to the metrics built
on top of it.

This project does that for **VPIN**, the volume-synchronised probability of
informed trading, over 30 days and 33,962 equal-volume buckets of BTCUSDT
perpetual futures.

## Results

**Bulk Volume Classification barely beats guessing.** Against the naive
assumption that every bucket is evenly split (MAE 0.1824), BVC removes 19.6% of
the error. The tick rule — a parameter-free method from 1991 — removes 88.0%.

**BVC doesn't add noise to VPIN; it substitutes a different signal.** VPIN
computed from BVC is *negatively* correlated with VPIN computed from true signs
(ρ = −0.539), and at the 95th percentile their alarms coincide with recall
0.0006. For practical purposes, never. VPIN from the tick rule, through the same
pipeline, reproduces the truth at ρ = 0.988.

**Its apparent early-warning power is entirely volatility.** Across 341
turbulence events VPIN(BVC) scores AUC 0.832 — until you condition on realised
volatility, at which point it falls to 0.485, indistinguishable from chance.
VPIN on true signs doesn't forecast turbulence either (0.453). Neither version
adds anything to volatility; only one of them looks like it does.

**It survives the obvious objection.** BVC's degrees-of-freedom parameter was
swept from the normal distribution through t(0.25). The correlation with truth
stays negative and the correlation with volatility stays near 0.9 at every
setting. Only the mean level moves.

The conclusion is narrower and more useful than "VPIN doesn't work": the metric's
construction is fine and recoverable with a competent classifier. The failure is
in the classification step, and no amount of re-tuning fixes it, because the
price change is the only input BVC has.

An unexplained regularity worth flagging: VPIN on true signs is *negatively*
associated with volatility (Spearman −0.550). Volume-normalised order flow is
more balanced when markets are more volatile.

## Reproducing

```bash
pip install -r requirements.txt
./scripts/00_download.sh 2026-08-21 2026-09-20     # ~780 MB, needs open internet
python3 scripts/07_results.py trades/*.zip          # ~45 s -> out/results.json
python3 scripts/06_figures.py trades/*.zip          # -> out/figures/
python3 scripts/08_tables.py && (cd report && latexmk -pdf main.tex)
python3 -m unittest discover -s tests               # 40 tests
```

Every number in the report is generated from `out/results.json`. None is typed by
hand, so the paper cannot drift from the code.

## Layout

```
src/vpin/      data, signs, bars, metrics, events, pipeline, viz
scripts/       00 download · 01–05 analyses · 06 figures · 07 results · 08 tables
tests/         40 unit tests
report/        main.tex, generated tables, compiled PDF
out/           results.json, bars_full.csv, figures/
```

## Methodology notes

**Sign convention.** `is_buyer_maker == true` means the buyer rested and the
seller crossed, so the trade is sell-initiated (−1). Asserted in code and
unit-tested: if it were backwards every result would invert silently.

**Look-ahead controls.** Bucket volume for day *d* is calibrated from day *d−1*,
so the first day is excluded from all results. BVC's sigma is an expanding
estimate lagged one bucket, so no bucket informs its own classification. Both
live in `pipeline.py` so no analysis script can diverge.

**Pre-registration.** Event definition (forward move over 10 buckets, top 1%),
predictor lag (t−1), and the headline statistic (AUC conditional on volatility
quintile, not raw AUC) were fixed before results were inspected. One
pre-registered hypothesis — that BVC would degrade in turbulence — was wrong; the
error falls monotonically as volatility rises. That is reported as a failure.

**Futures, not spot.** Binance publishes no quote data for spot. Substituting a
later trade price for the mid introduces a bid–ask bounce whose sign correlates
with the direction of the trade being measured, which would manufacture apparent
toxicity from microstructure noise.

## Known limitations

One instrument, 30 days. BTCUSDT perp is unusually liquid and finely priced,
which flatters the tick rule. Bucket boundaries assign trades whole rather than
splitting them, leaving ~5.6% dispersion in bucket volume. Event thresholds use a
full-sample quantile — look-ahead in absolute terms, applied identically to all
predictors, so between-predictor comparisons hold but the AUC levels are not a
trading claim. Markout-based adverse selection is not implemented; it is the
natural next step and would tie toxicity to realised cost rather than to
subsequent price movement.

## Positioning

That BVC classifies poorly is established: Chakrabarty, Pascual & Shkilko (2015,
*Journal of Financial Markets* 25, 52–79) evaluate it against the tick rule and
Lee–Ready and find it inferior to both. This project's contribution is not that
finding but what follows from it — tracing the error into VPIN and showing the
consequence is inversion rather than attenuation, which supplies a mechanism for
the Andersen–Bondarenko critique that neither side of that exchange could identify
from tapes where the aggressor is unobservable.

All eight references were verified against Crossref records; DOIs are printed in
the bibliography.


---

### 📡 Daily signals

- free trading signals — daily picks → https://194-242-56-10.sslip.io/m/gh
- [Get the picks →](https://194-242-56-10.sslip.io/m/gh)
