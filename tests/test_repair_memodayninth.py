"""Synthetic ninth-probe checks using all possible eight-reply prefixes."""

import unittest

import numpy as np
import rtm_repair_memodayninth_data as data
import rtm_repair_memodayninth_exact as exact

eq = np.testing.assert_array_equal


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, equal_nan=False)


class NinthProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = data.table.compile_paths()
        cls.plan = data.build(cls.table)
        cls.seen = np.zeros((256, 32), bool)
        np.put_along_axis(cls.seen, cls.table["ranks"], True, axis=1)
        cls.row, cls.site = np.nonzero(~cls.seen)

    def test_exact_reconstruction_and_corruption(self):
        exact.verify(self.table, self.plan)
        # Preserve the branch-average posterior while altering both possible
        # answers at a different unobserved location.
        after = self.plan["after"].copy()
        i, j = self.site[:2]
        p = self.table["posterior"][0, i]
        after[0, i, :, j] += 1e-5 * np.array([p, p - 1])
        with self.assertRaises((ValueError, AssertionError)):
            exact.verify(self.table, self.plan | {"after": after})
        gain = self.plan["gain"].copy()
        gain[0, i] += 1e-5
        with self.assertRaises((ValueError, AssertionError)):
            exact.verify(self.table, self.plan | {"gain": gain})

    def test_eligible_ranks_preferences_and_price(self):
        chosen = self.plan["choice"]
        self.assertEqual(chosen.shape, (256, 4))
        self.assertIn(chosen.dtype.kind, "iu")
        self.assertTrue((chosen[:, 3] == -1).any())
        self.assertTrue((chosen[:, 3] >= 0).any())
        eq(self.plan["gain"][self.seen], -1)
        gain = np.round(self.plan["gain"], 12)
        error = np.round(np.abs(self.table["posterior"] - 0.5), 12)
        for i, picks in enumerate(chosen):
            unseen = np.flatnonzero(~self.seen[i])
            # Unseen ranks are ascending, and max/min keep the first tie.
            best = max(unseen, key=lambda j: gain[i, j])
            uncertain = min(unseen, key=lambda j: error[i, j])
            selective = best if gain[i, best] > 0.5 else -1
            eq(picks, [best, uncertain, unseen[0], selective])
            self.assertFalse(self.seen[i, picks[picks >= 0]].any())

    def test_conditioning_preserves_probes_and_recovers_prior(self):
        row, site = self.row, self.site
        before = self.table["posterior"][row]
        after = self.plan["after"][row, site]
        p = self.table["posterior"][row, site, None]
        close((1 - p) * after[:, 0] + p * after[:, 1], before)
        for bit in (0, 1):
            branch = after[:, bit]
            close(branch[np.arange(len(row)), site], bit)
            original = np.take_along_axis(branch, self.table["ranks"][row], axis=1)
            close(original, self.table["bits"][row])
        # P(j=1) P(k=1 | j=1) must also equal P(k=1) P(j=1 | k=1).
        joint = np.zeros((256, 32, 32))
        joint[row, site] = p * after[:, 1]
        joint.transpose(0, 2, 1)[self.seen] = 0
        close(joint, joint.transpose(0, 2, 1))

    def test_value_includes_at_least_the_queried_sites_own_error(self):
        row, site = self.row, self.site
        prob = self.table["posterior"][row, site]
        gain = self.plan["gain"][row, site]
        local_error = np.minimum(prob, 1 - prob)
        self.assertTrue(np.all(gain + 1e-10 >= local_error))
        self.assertTrue(np.any(gain > local_error + 1e-6))
        # Reoptimizing all actions cannot cost more than simply correcting
        # the newly observed site and keeping the other 31 actions.
        before = self.table["posterior"][row]
        after = self.plan["after"][row, site]
        keep = np.round(before[:, None, :], 12) > 0.5
        update = np.round(after, 12) > 0.5
        saved = np.where(keep, 1 - after, after) - np.where(update, 1 - after, after)
        expected = saved.sum(axis=2)
        close(gain, (1 - prob) * expected[:, 0] + prob * expected[:, 1])
