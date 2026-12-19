"""Check cohort isolation, pairing axes and integration over past error reports."""

import unittest

import numpy as np
import rtm_pair_confirm as trial
import rtm_pair_drift as drift


class Confirmation(unittest.TestCase):
    def test_context(self):
        original = trial.rep.families, trial.rep.trial.SPLITS, trial.rep.__file__
        splits = set()
        for cohort in trial.COHORTS:
            with trial.active(cohort):
                self.assertEqual(trial.rep.__file__, trial.__file__)
                self.assertEqual(trial.study.probe.RUNS, (cohort,))
                self.assertTrue(splits.isdisjoint(trial.rep.trial.SPLITS))
                splits.update(trial.rep.trial.SPLITS)
            self.assertEqual(original, (trial.rep.families, trial.rep.trial.SPLITS, trial.rep.__file__))

    def test_pairing(self):
        off = np.arange(32 * 4 * 8 * 2).reshape(32, 4, 8, 2)
        on = off + 10000
        flags = np.array([[True, True], [True, False], [False, True], [False, False]])
        checked = np.where(flags[None, :, None, :], on, off)
        pairs = np.stack(drift.cal.pair.align(off, on * 0 + off, on, off, checked))
        for bit in range(2):
            for other in range(2):
                for position in range(2):
                    row = (bit, other) if position == 0 else (other, bit)
                    group = 3 - 2 * row[0] - row[1]
                    np.testing.assert_array_equal(
                        pairs[bit, 1 + bit, :, position, other], checked[:, group, :, position]
                    )

    def test_beta(self):
        for n in (4, 16, 64):
            for p in (0, 0.05, 0.2, 0.5):
                self.assertAlmostEqual(drift.cal.binomial(n, p) @ np.arange(n + 1), n * p)
            self.assertAlmostEqual(drift.evidence(0, n), 1 / (1 + n))
        self.assertGreater(drift.posterior(0, 0)[0], drift.posterior(0, 8)[0])
        self.assertEqual(drift.posterior(64, 16)[1]["adaptive"], 0.5)

    def test_group_bound(self):
        import rtm_pair_scale_bound as bound

        p = np.array([0.1, 0.8, 0.2, 0.3, 0.5, 0.5])
        y = np.array([1, 0, 0, 1, 0, 1])
        d = np.array([0.2, -0.5, 0.4, 0.1, 0.0, 0.0])
        g = np.repeat([0, 1, 2], 2)
        score = bound.best(y, p, d, g)
        grid = np.linspace(0, 1, 1001)[:, None]
        brute = np.mean([np.min(((p[g == k] + grid * d[g == k] - y[g == k]) ** 2).mean(1)) for k in range(3)])
        self.assertLessEqual(score["brier"], brute + 1e-12)
        self.assertLess(brute - score["brier"], 1e-7)

    def test_equal_influence(self):
        import rtm_pair_unchecked as method

        rng = np.random.default_rng(855)
        x, y = rng.normal(size=(5, 6, 16)), rng.normal(size=(5, 6, 1))
        x[..., 4] = 1
        test = rng.normal(size=(5, 6, 16))
        expected = method.fit.utility.internal.ridge(x, y, test)
        got = method.weighted_ridge(x, y, test, np.full((5, 6), 0.25))
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=0)

    def test_verified_support(self):
        import rtm_pair_unchecked as method

        x = np.zeros((2, 16))
        x[0, [8, 9, 12, 13]] = [0.15, 0.10, 0.05, 0.20]
        x[1, [10, 11, 14, 15]] = [0.10, 0.05, 0.15, 0.20]
        r, off, on, verified = method.decode(x)
        np.testing.assert_array_equal(verified, [False, True])
        np.testing.assert_allclose(r, [0.5, 0.7])
        np.testing.assert_allclose(off + r * (on - off), [0.6, 0.5])
        x[0, 11] = 0.01
        with self.assertRaises(AssertionError):
            method.decode(x)

    def test_time_visibility(self):
        import rtm_pair_temporal as temporal

        x = np.random.default_rng(856).random((8, 32, 8, 4))
        ref = temporal.features(x)
        for t in range(8):
            changed = x.copy()
            changed[:, :, t + 1 :] = 0
            for key, values in temporal.features(changed).items():
                np.testing.assert_array_equal(values[:, :, : t + 1], ref[key][:, :, : t + 1])
        np.testing.assert_array_equal(ref["ordered"][:, :, 0], ref["copies"][:, :, 0])
        np.testing.assert_array_equal(ref["ordered"][:, :, 1:, 4:8], x[:, :, :-1])

    def test_reactivation(self):
        import rtm_pair_reactivation as probe

        x = np.zeros((1, 3, 3, 4))
        x[..., 2] = 1
        x[..., 0] = [[[0.5, 0.5, 0.5], [0.8, 0.2, 0.1], [0.7, 0.2, 0.9]]]
        truth = np.array([[[0], [0], [1]]])
        report = probe.audit(x, truth, np.broadcast_to(truth, (1, 3, 3)))
        self.assertEqual([g["environments"] for g in report["groups"].values()], [1, 1, 1])
        self.assertEqual(report["transitions"]["withdraw"]["incorrect"]["n"], 1)
        self.assertEqual(report["transitions"]["activate"]["repeat"]["toward"], 1)
        self.assertEqual(report["brier"]["verified"], 0)

    def test_trigger_prefix(self):
        import rtm_pair_trigger as trigger

        paths = np.random.default_rng(858).random((4, 32, 8))
        for k in (1, 2):
            active, event = trigger.triggers(paths, k)
            for length in range(2, 9):
                a, e = trigger.triggers(paths[:, :, :length], k)
                np.testing.assert_array_equal(active[:, :, : length - 1], a)
                np.testing.assert_array_equal(event[:, :, : length - 1], e)
            np.testing.assert_array_equal(event.cumsum(-1), active)
