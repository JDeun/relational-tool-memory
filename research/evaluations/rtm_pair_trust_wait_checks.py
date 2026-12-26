"""R890–893. Temporal isolation, evidence interventions, and small exact cases."""

import unittest

import numpy as np
import rtm_pair_blind_bands as bands
import rtm_pair_trust_ceiling as ceiling

wait = ceiling.wait


class SelectiveTrust(unittest.TestCase):
    def test_no_claim_on_empty_or_one_source(self):
        mask = np.zeros((128, 8), bool)
        self.assertFalse(bands.paired(mask, np.ones_like(mask))["pass"])
        mask[0] = True
        self.assertFalse(bands.paired(mask, np.ones_like(mask))["pass"])

    def test_empirical_terms(self):
        for t in (0, 1):
            r = np.linspace(0, 1, 100)
            for on in (0.1, 0.9):
                rows, error = wait.error.terms(r, 0.5, on, t, np.ones_like(r))
                self.assertLess(error, 1e-12)
                self.assertEqual(rows["checkVsMix"][99 * t], 0.0)

    def test_hidden_labels_do_not_change_choices(self):
        rng = np.random.default_rng(89202)
        x = rng.dirichlet(np.ones(8), (128, 8, 2)).reshape(128, 8, 16) / 2
        truth = rng.random(128) > 0.5
        y = (rng.random((128, 8)) > 0.5).astype(float)
        rank = {m: rng.random(y.shape) for m in wait.models}
        novel = np.ones(128, bool)
        ref = wait.evaluate(x, truth, y, novel, rank)
        other = wait.evaluate(x, ~truth, 1 - y, novel, rank)
        self.assertEqual(ref["schedules"], other["schedules"])
        self.assertNotEqual(ref["brier"]["none"], other["brier"]["none"])

    def test_wait_until_last_keeps_a_real_choice(self):
        mid = np.zeros((8, 8), bool)
        delta = np.eye(8)
        times = np.array([7, 7, 8, 8, 8, 8, 8, 8])
        values, choice = ceiling.block(mid, delta, times)
        self.assertTrue(choice)
        self.assertEqual(values, [0.0, 1.0, 2.0])

    def test_unique_crossings_leave_no_ranking_choice(self):
        mid = np.eye(8, dtype=bool)
        delta = np.eye(8)
        times = np.array([0, 1, 8, 8, 8, 8, 8, 8])
        values, choice = ceiling.block(mid, delta, times)
        self.assertFalse(choice)
        self.assertEqual(values, [2.0, 2.0, 2.0])
