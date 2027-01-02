"""R2306–2308. Enumerate all three-slot histories and check the online shortcut."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_current_alarm_fallback as run


class Fallback(unittest.TestCase):
    def test_all_histories(self):
        a, b, c = (
            np.array(list(itertools.product((-1.0, 0.0), repeat=9)))
            .reshape(-1, 3, 3)
            .transpose(1, 0, 2)
        )
        v = run.vote(a, b, c)
        ref = np.where((b >= 0) == (c >= 0), c, a)
        np.testing.assert_array_equal(v >= 0, ref >= 0)
        j = run.old.decisions(v)
        for t in range(3):
            np.testing.assert_array_equal(run.reach(j)[:, t], (v[:, :t] < 0).all(1))
            other = a.copy()
            other[:, t:] = -1 - other[:, t:]
            np.testing.assert_array_equal(run.vote(other, b, c)[:, :t], v[:, :t])
        self.assertTrue((j == 3).any())

    def test_disagreement_then_consensus(self):
        a = np.array([[[1.0, 1.0, -1.0]]] * len(run.W)).transpose(1, 0, 2)
        b = a.copy()
        b[..., 0] = -1
        c = -np.ones_like(a)
        j, stats = run.screens(np.stack([a, c, a, b]), b)
        self.assertTrue((j["fallback"] == 1).all())
        np.testing.assert_allclose(stats["fallback"]["reached"], [1, 1, 0])
        np.testing.assert_allclose(stats["fallback"]["needed"], [0, 1, 0])
        np.testing.assert_allclose(stats["fallback"]["overridden"], [1, 0, 0])

    def test_invalid(self):
        a = np.zeros((1, 3))
        with self.assertRaises(AssertionError):
            run.vote(a, a, a + np.nan)
