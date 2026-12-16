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
