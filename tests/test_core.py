# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Tests for the sign, bar and BVC primitives.

The sign convention test is the most important one in the project: if it is
backwards, every result inverts and nothing downstream would reveal it.
"""

import sys, unittest, zipfile, tempfile, os
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vpin import bars, data, signs


def make_zip(rows, path):
    csv = "id,price,qty,quote_qty,time,is_buyer_maker\n" + "\n".join(rows)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x-trades-2026-01-01.csv", csv)
    return path


class TestSignConvention(unittest.TestCase):

    def test_buyer_maker_true_is_sell_initiated(self):
        with tempfile.TemporaryDirectory() as d:
            p = make_zip([
                "1,100.0,1.0,100.0,1700000000000,true",    # seller crossed -> -1
                "2,100.0,2.0,200.0,1700000000001,false",   # buyer crossed  -> +1
            ], os.path.join(d, "t.zip"))
            df = data.load_trades(p)
        self.assertEqual(list(df["true_sign"]), [-1, 1])

    def test_rejects_non_monotonic_time(self):
        with tempfile.TemporaryDirectory() as d:
            p = make_zip([
                "1,100.0,1.0,100.0,1700000000005,false",
                "2,100.0,1.0,100.0,1700000000001,false",
            ], os.path.join(d, "t.zip"))
            with self.assertRaises(ValueError):
                data.load_trades(p)

    def test_rejects_bad_flag_values(self):
        with tempfile.TemporaryDirectory() as d:
            p = make_zip(["1,100.0,1.0,100.0,1700000000000,maybe"], os.path.join(d, "t.zip"))
            with self.assertRaises(ValueError):
                data.load_trades(p)


class TestTickRule(unittest.TestCase):

    def test_upticks_and_downticks(self):
        out = signs.tick_rule(np.array([10.0, 11.0, 9.0, 12.0]))
        self.assertEqual(list(out[1:]), [1, -1, 1])

    def test_zero_tick_carries_previous_sign(self):
        out = signs.tick_rule(np.array([10.0, 11.0, 11.0, 11.0, 10.0]))
        self.assertEqual(list(out), [1, 1, 1, 1, -1])

    def test_leading_flats_backfill_from_first_move(self):
        # First real move is DOWN, so the flat prefix must be -1, not +1.
        out = signs.tick_rule(np.array([10.0, 10.0, 10.0, 9.0]))
        self.assertEqual(list(out), [-1, -1, -1, -1])

    def test_completely_flat_path_carries_no_information(self):
        out = signs.tick_rule(np.array([10.0] * 5))
        self.assertTrue((out == 0).all())

    def test_empty(self):
        self.assertEqual(signs.tick_rule(np.array([])).size, 0)


class TestBVC(unittest.TestCase):

    def test_zero_change_splits_evenly(self):
        self.assertAlmostEqual(float(signs.bvc_buy_fraction(np.array([0.0]), 1.0)[0]), 0.5)

    def test_monotonic_in_price_change(self):
        f = signs.bvc_buy_fraction(np.array([-3.0, -1.0, 0.0, 1.0, 3.0]), 1.0)
        self.assertTrue(np.all(np.diff(f) > 0))

    def test_bounded_unit_interval(self):
        f = signs.bvc_buy_fraction(np.array([-50.0, 0.0, 50.0]), 1.0)
        self.assertTrue(np.all((f >= 0) & (f <= 1)))

    def test_student_t_has_fatter_tails_than_normal(self):
        z = np.array([2.5])
        self.assertLess(float(signs.bvc_buy_fraction(z, 1.0, dof=3)),
                        float(signs.bvc_buy_fraction(z, 1.0)))

    def test_rejects_bad_sigma(self):
        for bad in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                signs.bvc_buy_fraction(np.array([1.0]), bad)


class TestBars(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "time": [1, 2, 3, 4, 5, 6],
            "price": [100.0, 101.0, 102.0, 101.0, 100.0, 99.0],
            "qty": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "true_sign": np.array([1, 1, -1, -1, 1, -1], dtype=np.int8),
        })

    def test_bucket_assignment_is_by_cumulative_volume(self):
        ids = bars.volume_bar_ids(self.df["qty"].to_numpy(), 2.0)
        self.assertEqual(list(ids), [0, 1, 1, 2, 2, 3])

    def test_buy_fraction_matches_hand_count(self):
        ids = np.array([0, 0, 0, 1, 1, 1])
        tick = signs.tick_rule(self.df["price"].to_numpy())
        out = bars.aggregate(self.df, ids, tick, drop_last=False)
        # bar 0: signs +1,+1,-1 over equal size -> 2/3 buy volume
        self.assertAlmostEqual(out.loc[0, "true_buy_frac"], 2 / 3)
        self.assertAlmostEqual(out.loc[1, "true_buy_frac"], 1 / 3)

    def test_last_partial_bucket_is_dropped(self):
        ids = np.array([0, 0, 0, 1, 1, 1])
        tick = signs.tick_rule(self.df["price"].to_numpy())
        self.assertEqual(len(bars.aggregate(self.df, ids, tick, drop_last=True)), 1)

    def test_fractions_are_valid_probabilities(self):
        ids = bars.volume_bar_ids(self.df["qty"].to_numpy(), 2.0)
        tick = signs.tick_rule(self.df["price"].to_numpy())
        out = bars.aggregate(self.df, ids, tick, drop_last=False)
        for c in ("true_buy_frac", "tick_buy_frac"):
            self.assertTrue(((out[c] >= 0) & (out[c] <= 1)).all())

    def test_volume_conserved_across_buckets(self):
        ids = bars.volume_bar_ids(self.df["qty"].to_numpy(), 2.0)
        tick = signs.tick_rule(self.df["price"].to_numpy())
        out = bars.aggregate(self.df, ids, tick, drop_last=False)
        self.assertAlmostEqual(out["volume"].sum(), self.df["qty"].sum())


class TestAgreement(unittest.TestCase):

    def test_perfect_and_inverted(self):
        t = np.array([1, -1, 1, -1])
        self.assertEqual(signs.agreement(t, t)["accuracy"], 1.0)
        self.assertEqual(signs.agreement(-t, t)["accuracy"], 0.0)

    def test_signed_bias_detects_over_reporting_buys(self):
        tru = np.array([1, -1, 1, -1])
        est = np.array([1, 1, 1, -1])
        self.assertGreater(signs.agreement(est, tru)["signed_bias"], 0)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            signs.agreement(np.array([1, 1]), np.array([1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)


from vpin import metrics as M  # noqa: E402


class TestVPIN(unittest.TestCase):

    def test_all_buy_volume_is_maximal_imbalance(self):
        self.assertTrue(np.allclose(M.order_imbalance([1.0, 0.0]), [1.0, 1.0]))

    def test_balanced_bucket_is_zero_imbalance(self):
        self.assertAlmostEqual(float(M.order_imbalance([0.5])[0]), 0.0)

    def test_matches_the_definition_by_hand(self):
        # |2f-1| = .6,.2,.0 -> rolling mean of 3 = 0.2666...
        out = M.vpin([0.8, 0.4, 0.5], window=3)
        self.assertTrue(np.isnan(out[0]) and np.isnan(out[1]))
        self.assertAlmostEqual(out[2], (0.6 + 0.2 + 0.0) / 3)

    def test_leading_window_is_nan_not_partial(self):
        out = M.vpin([0.9] * 5, window=4)
        self.assertEqual(int(np.isnan(out).sum()), 3)

    def test_rejects_fractions_outside_unit_interval(self):
        with self.assertRaises(ValueError):
            M.order_imbalance([1.5])

    def test_vpin_is_bounded(self):
        rng = np.random.default_rng(0)
        out = M.vpin(rng.uniform(0, 1, 500), window=50)
        out = out[np.isfinite(out)]
        self.assertTrue(np.all((out >= 0) & (out <= 1)))

    def test_tail_agreement_identical_series_is_perfect(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=500)
        r = M.tail_agreement(x, x, q=0.95)
        self.assertAlmostEqual(r["recall"], 1.0)
        self.assertAlmostEqual(r["jaccard"], 1.0)

    def test_tail_agreement_independent_series_is_poor(self):
        rng = np.random.default_rng(2)
        r = M.tail_agreement(rng.normal(size=5000), rng.normal(size=5000), q=0.95)
        self.assertLess(r["recall"], 0.25)


from vpin import events as E  # noqa: E402


class TestEvents(unittest.TestCase):

    def test_forward_move_is_absolute_and_right_aligned(self):
        out = E.forward_move([100.0, 101.0, 99.0, 105.0], horizon=2)
        self.assertAlmostEqual(out[0], 1.0)    # |99 - 100|
        self.assertAlmostEqual(out[1], 4.0)    # |105 - 101|
        self.assertTrue(np.isnan(out[2]) and np.isnan(out[3]))

    def test_forward_move_rejects_bad_horizon(self):
        with self.assertRaises(ValueError):
            E.forward_move([1.0, 2.0], 0)

    def test_labels_pick_the_upper_tail(self):
        f = np.arange(100.0)
        lab = E.label_events(f, q=0.95)
        self.assertEqual(lab.sum(), 5)
        self.assertTrue(lab[-1] and not lab[0])

    def test_nan_forward_move_is_never_an_event(self):
        lab = E.label_events(np.array([1.0, 2.0, np.nan]), q=0.5)
        self.assertFalse(lab[2])

    def test_auc_perfect_and_inverted_and_random(self):
        y = np.array([False] * 50 + [True] * 50)
        s = np.arange(100.0)
        self.assertAlmostEqual(E.auc(s, y), 1.0)
        self.assertAlmostEqual(E.auc(-s, y), 0.0)
        rng = np.random.default_rng(0)
        self.assertAlmostEqual(E.auc(rng.normal(size=4000),
                                     rng.random(4000) < 0.1), 0.5, places=1)

    def test_auc_without_both_classes_is_nan(self):
        self.assertTrue(np.isnan(E.auc(np.arange(10.0), np.zeros(10, bool))))

    def test_conditional_auc_kills_a_pure_proxy(self):
        """The exact failure mode this function exists to detect.

        The score is a near-copy of the stratifier, and events occur only in the
        stratifier's top quintile but at RANDOM within it. Unconditionally the
        score looks strongly predictive; once you condition on the stratifier it
        knows nothing. This is the shape we expect from a volatility proxy.
        """
        rng = np.random.default_rng(3)
        z = rng.normal(size=6000)
        s = z + rng.normal(scale=0.01, size=6000)
        top = np.flatnonzero(z > np.quantile(z, 0.80))
        y = np.zeros(6000, dtype=bool)
        y[rng.choice(top, size=300, replace=False)] = True

        self.assertGreater(E.auc(s, y), 0.85)              # looks predictive
        tab = E.conditional_auc(s, y, z, n_strata=5)
        self.assertLess(abs(tab.attrs["pooled"] - 0.5), 0.08)   # knows nothing

    def test_conditional_auc_keeps_genuine_signal(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=6000)
        s = rng.normal(size=6000)
        y = s > np.quantile(s, 0.95)          # label depends on s, not z
        tab = E.conditional_auc(s, y, z, n_strata=5)
        self.assertGreater(tab.attrs["pooled"], 0.9)

    def test_lead_profile_shape_and_ordering(self):
        s = np.arange(200.0)
        y = np.zeros(200, bool); y[[100, 150]] = True
        p = E.lead_profile(s, y, lags=5)
        self.assertEqual(len(p), 6)
        self.assertEqual(p["lag"].iloc[0], 5)
        self.assertEqual(p["lag"].iloc[-1], 0)


class TestBVCVectorSigma(unittest.TestCase):
    """A per-bar trailing sigma is the production path; it must match the loop."""

    def test_array_sigma_matches_elementwise(self):
        dp = np.array([-2.0, 0.0, 3.0, 7.0])
        sg = np.array([1.0, 2.0, 0.5, 4.0])
        vec = signs.bvc_buy_fraction(dp, sg, dof=0.5)
        loop = np.array([signs.bvc_buy_fraction(np.array([d]), s, dof=0.5)[0]
                         for d, s in zip(dp, sg)])
        self.assertTrue(np.allclose(vec, loop))

    def test_array_sigma_rejects_nonpositive_entries(self):
        with self.assertRaises(ValueError):
            signs.bvc_buy_fraction(np.array([1.0, 2.0]), np.array([1.0, 0.0]))
