"""R2339–2341. Tied ranks, causal delays and exhaustive permutation selection."""

import unittest

import numpy as np
import rtm_carry_online_current_alarm_assignment as run


class Assignment(unittest.TestCase):
    def test_ties(self):
        d = run.rank(np.array([0.2, 0.3, 0.1, 0.2 + 1e-14, 0.2 - 1e-14]))
        self.assertEqual(d["rank"], [2, 4])
        self.assertEqual(d["better"], 1)

    def test_previous(self):
        x = np.arange(24).reshape(2, 3, 4)
        np.testing.assert_array_equal(run.lag(x), x[:, [0, 0, 1]])
        x[:, 2] = 0
        np.testing.assert_array_equal(run.lag(x), x[:, [0, 0, 1]])

    def test_permutations(self):
        p = np.eye(4)[:3]
        v = np.array([[-1.0, 1.0, 2.0, -2.0]] * 3)
        j = run.alternatives(p, np.full_like(p, 0.25), v, np.zeros(3))
        self.assertEqual(j[0], 1)
        self.assertEqual(j[-1], 0)
        self.assertEqual(j[-2], 2)
        self.assertEqual(j[-3], 0)
        self.assertEqual((j[:24] == 0).sum(), 12)
        self.assertEqual(len(set(run.PERMS)), 24)
