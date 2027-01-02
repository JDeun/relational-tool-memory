"""Synthetic checks for replay with answers that need not be complementary."""

import unittest

import numpy as np
from rtm_repair_memodaycontrastread_score import replay, site_counts

eq = np.testing.assert_array_equal


def history():
    return {
        "weight": np.full((64, 32), 2, dtype=np.int8),
        "change": np.zeros((64, 4, 64, 32), dtype=np.int8),
        "decision": np.zeros((64, 4, 64, 5, 32), dtype=np.int8),
    }


class ContrastReadTest(unittest.TestCase):
    def test_swap_outputs_instead_of_negating_answers(self):
        truth = np.tile(np.array([[0, 0, 1, 1], [0, 1, 0, 1]])[:, None], (1, 64, 1))
        pred = np.zeros((7, 2, 64, 4), dtype=np.int8)
        pred[0] = truth
        pred[2] = truth[::-1]
        pred[3, 1, 35, 0] = 1  # Distinct answers on an agreement.
        pred[4, 1, 35, 1] = 1  # Distinct answers on a conflict.
        pred[5] = 1 - truth
        known, swapped, limit = site_counts(pred, truth)
        for table in (known, swapped, limit):
            self.assertEqual(table.shape, (7, 32))
        eq(known[:, 17], [16, 8, 8, 7, 9, 0, 8])
        eq(swapped[:, 17], [8, 8, 16, 7, 7, 8, 8])
        eq(limit[:, 17], [8, 0, 8, 2, 2, 8, 0])
        eq(limit[3:5].sum(axis=1), [2, 2])
        self.assertTrue((np.abs(known - swapped) <= limit).all())

    def test_weighted_actions_and_separate_exceptions(self):
        raw = history()
        raw["weight"][:, :2] = [1, 3]
        change, decision = raw["change"], raw["decision"]
        change[:, :2, :, 0] = 1
        change[:, 0, :, 1] = 1
        change[:, 3, :, 2] = 1
        decision[..., 0, :] = change
        decision[..., 0, 1] = 0
        decision[:, :3, :, 2, :] = change[:, :3]
        decision[..., 4, :] = change
        decision[..., 4, 0] = 0
        known = np.full((7, 32), 16)
        known[:, :2] = [12, 14]
        swapped = known - 8
        known[1] = 12
        swapped[1] = known[1]  # One reader never uses the selected source.
        s = replay(raw, known, swapped)
        # Perfect source selection earns 512 - 4/2 - 2*3/2 = 507.
        # Missing site 0 costs four hits, site 1 twelve, and site 2 eight.
        primary = np.tile([507 - 20 / 3, 503, 507, 507 - 8 / 3], (7, 1))
        exceptions = np.tile([499, 507, 499, 507], (7, 1))
        primary[1] = exceptions[1] = 384
        np.testing.assert_allclose(s["primary"], primary)
        eq(s["exceptions"], exceptions)
        eq(s["probeCI"][[0, 1]], [[4, 4], [0, 0]])
        eq(s["probe"], [True, False, True, True, True, True, True])

    def test_probe_needs_mean_and_positive_history_interval(self):
        raw = history()
        # The extra check fixes all errors of arm 0. Half the histories
        # disagree on site 0, a quarter on site 1 and just one on sites 2–9.
        wrong = raw["decision"][:, :3, :, 0, :]
        wrong[:32, :, :, 0] = 1
        wrong[:16, :, :, 1] = 1
        wrong[0, :, :, 2:10] = 1
        known = np.full((7, 32), 12)
        swapped = known.copy()
        swapped[0, 0] -= 2
        swapped[1, 1] -= 2
        swapped[2, 2:10] -= 8
        s = replay(raw, known, swapped)
        eq(s["primary"][:, 2] - s["primary"][:, 1], [1, 0.5, 1, 0, 0, 0, 0])
        self.assertGreater(s["probeCI"][0, 0], 0)
        self.assertGreater(s["probeCI"][1, 0], 0)
        self.assertEqual(s["probeCI"][2, 0], 0)
        eq(s["probe"], [True, False, False, False, False, False, False])
