import unittest

import numpy as np
from rtm_carry_online_budget_confirmation_source_order_cause_audit import audit


class OrderCauseAudit(unittest.TestCase):
    def setUp(self):
        x, y = (0, 0, 1), (0, 1, 0)
        self.old = np.array([x, x, y, y, x])
        self.new = np.array([0, 0, 0])
        self.link = np.array([[0.2, 0.8], [0.75, 0.25]])
        self.skip = (-1, -1)

    def expected(self, target, shared, code=0):
        prob = shared * np.array(target)
        law = np.zeros((2, 8))
        law[:, code] = prob
        law[[0, 1], [2, 1]] = 1 - prob
        return law

    def test_observation_updates_both_targets(self):
        # An unchanged bit is compatible with a joint change on the other peer.
        for observed, chance in [(1, 1 / 6), (0, 1.0)]:
            before, after = audit(self.old, self.new, self.link, (1, 1), observed)
            self.assertEqual(before.dtype, np.float64)
            self.assertEqual(after.dtype, np.float64)
            np.testing.assert_allclose(before, self.expected(self.link[1], 0.5))
            np.testing.assert_allclose(after, self.expected(self.link[1], chance))

    def test_choose_first_discriminating_bit_with_tied_peers(self):
        current = np.ones(3, dtype=int)
        link = np.array([[0.5, 0.5], [1.0, 0.0]])
        before, after = audit(self.old, current, link, (0, 0), 1)
        np.testing.assert_allclose(before, self.expected(link[1], 0.5, 7))
        np.testing.assert_allclose(after, self.expected(link[1], 1, 7))
        for action in ((1, 0), (0, 1), (0, 2), self.skip):
            with self.assertRaises(ValueError):
                audit(self.old, current, link, action, 1)

    def test_unchanged_reference_precludes_global_change(self):
        for link in (self.link, np.eye(2)):
            before, after = audit(self.old, self.old[0], link, self.skip, -1)
            np.testing.assert_array_equal(before, self.expected(link[1], 0))
            np.testing.assert_array_equal(before, after)
            with self.assertRaises(ValueError):
                audit(self.old, self.old[0], link, (1, 1), 1)

    def test_probe_cost_boundary(self):
        # At target probabilities (1/2,1/2), p=24/37 gives gain 0.06.
        for p in (0.5, 24 / 37 - 1e-8, 24 / 37):
            link = np.array([[p, 1 - p], [0.5, 0.5]])
            before, after = audit(self.old, self.new, link, self.skip, -1)
            np.testing.assert_allclose(before, self.expected(link[1], 0.5))
            np.testing.assert_array_equal(before, after)
            with self.assertRaises(ValueError):
                audit(self.old, self.new, link, (0, 2), 0)
        p = 24 / 37 + 1e-8
        link = np.array([[p, 1 - p], [0.5, 0.5]])
        audit(self.old, self.new, link, (0, 2), 0)
        with self.assertRaises(ValueError):
            audit(self.old, self.new, link, self.skip, -1)

    def test_compare_to_closed_form_on_synthetic_probabilities(self):
        for p0 in (0.0, 0.17, 0.49, 0.5, 0.56, 0.84, 1.0):
            for u0 in (0.0, 0.26, 0.5, 0.66, 1.0):
                link = np.array([[p0, 1 - p0], [u0, 1 - u0]])
                p = max(p0, 1 - p0)
                gain = 0.5 * np.mean(link[1] ** 2) * p / (2 - p)
                if gain <= 0.06:
                    choices = [(self.skip, -1, 0.5)]
                else:
                    act = (0, 2) if p0 >= 0.5 else (1, 1)
                    choices = [(act, 0, 1), (act, 1, (1 - p) / (2 - p))]
                for action, reply, chance in choices:
                    before, after = audit(self.old, self.new, link, action, reply)
                    np.testing.assert_allclose(before, self.expected(link[1], 0.5))
                    np.testing.assert_allclose(after, self.expected(link[1], chance))

    def test_invalid_inputs_and_leaked_observations(self):
        for old, new, link in [
            (self.old[:-1], self.new, self.link),
            (self.old * 2, self.new, self.link),
            (self.old, self.new[:2], self.link),
            (self.old, self.old[2], self.link),
            (self.old, self.new, self.link[0]),
            (self.old, self.new, self.link * 0.9),
            (self.old, self.new, [[0.5, 0.5], [np.nan, 0.5]]),
            (self.old, self.new, [[0.5, 0.5], [-0.2, 1.2]]),
        ]:
            with self.assertRaises(ValueError):
                audit(old, new, link, (1, 1), 0)
        for action, reply in [((1, 1), -1), ((1, 1), 2), ((0, 2), 1), ((1, 1), True)]:
            with self.assertRaises(ValueError):
                audit(self.old, self.new, self.link, action, reply)
        with self.assertRaises(ValueError):
            audit(self.old, self.new, np.full((2, 2), 0.5), self.skip, 0)
