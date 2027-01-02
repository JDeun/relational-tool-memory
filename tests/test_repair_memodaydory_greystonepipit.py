import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_greystonepipit as x


class Confidence(unittest.TestCase):
    def test_convex(self):
        u = np.array([0.01, 0.70, 0.90])
        p = 1.0 - u
        np.testing.assert_array_equal(x.mix(u, p, 0), u)
        np.testing.assert_array_equal(x.mix(u, p, 4), p)
        np.testing.assert_allclose(x.mix(u, p, 2), 0.5)

    def test_ranking(self):
        for j in range(1, 9):
            u = j / 8
            p = np.array([0.12, 0.33, 0.55])
            a = u * p
            a[0] += 1 - u
            self.assertEqual(a[1:].argmax(), 1)
            self.assertAlmostEqual(a[2] - a[0], u * (1 + p[2] - p[0]) - 1)

    def test_same_actions(self):
        seed = 234956001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                row = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
            self.assertEqual(row["reports"]["memory"], row["reports"]["half"])

    def test_hold(self):
        seed = 234956002
        model = x.unpack(x.train(seed)["params"])
        for arm in ("expanded", "mask", "full", "memory"):
            diag = []
            _item, t = x.episode(seed, 0, 64, *model, arm, True, trace=diag)
            self.assertEqual(len(diag), 10)
            self.assertEqual(len(t), 9)
            self.assertLessEqual(diag[5], diag[6])
