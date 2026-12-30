import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_orchardridgeauk as x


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

    def test_study(self):
        seed = 237956001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                r = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
                for high, low, _ in r["groups"]:
                    self.assertEqual(high[0], low[0])
