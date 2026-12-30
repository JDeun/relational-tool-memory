import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_frostglenpipit as x


class EarlyScore(unittest.TestCase):
    def test_value(self):
        prob = np.array([0.9, 0.95, 0.5])
        m = np.array([0.1, 0.2, 0.9])
        p = np.array([[0.3, 0.4, 0.0]])
        q = np.array([[0.03, 0.28, 0.05]])
        v, g, _ = x.value((m, p, q), prob, np.zeros(3, int), True)
        self.assertAlmostEqual(v[0], 0.0)
        self.assertGreater(v[2], 0.0)
        self.assertEqual(g[2], 0.0)

    def test_ties(self):
        scores = np.array([0.1, 0.4, 1.0, 1.0, 0.3, 0.6, 0.9])
        labels = x.match(
            scores,
            np.array([1, 1, 1, 1, 1, 0, 1], bool),
            np.array([1, 1, 2, 2, 3, 3, 3]),
        )
        np.testing.assert_array_equal(labels, [-1, 1, 0, 0, -1, 0, 1])

    def test_strata(self):
        a = x.strata(
            np.array([0.001, 0.008, 0.001, 0.008]),
            np.array([0.0, 0.0, 0.2, 0.2]),
            np.full(4, 0.9),
        )
        self.assertEqual(len(np.unique(a)), 4)

    def test_assignment(self):
        initial = np.array([1, 0, 0, 1, 0, 1], bool)
        candidates = np.array([1, 1, 0, 1, 1, 1], bool)
        order = np.array([1, 1, 1, 2, 2, 2])
        z = x.allocate(initial, candidates, order, np.array([1, 3, 6, 2, 2, 2]))
        np.testing.assert_array_equal(z, [False, True, False, True, False, True])

    def test_likelihood(self):
        w = np.array([[0.8, 0.3], [0.2, 0.7]])
        p = np.array([0.2, 0.9])
        q = x.prior_change(w, p, np.array([1, 0], bool), 1.0)
        self.assertAlmostEqual(q[0, 0] / q[1, 0], 4 * 4 * 0.55 / 0.45)
        np.testing.assert_array_equal(w[:, 1], q[:, 1])

    def test_study(self):
        seed = 238166001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                r = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
                for high, low, _ in r["groups"]:
                    self.assertEqual(high[0], low[0])
