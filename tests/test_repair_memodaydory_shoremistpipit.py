import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_shoremistpipit as x


class Shared(unittest.TestCase):
    def test_balance(self):
        self.assertEqual(
            sorted(x.shifted(240366001 + 100 * k, k) for k in (1, 3, 5, 7)),
            [0, 1, 2, 3],
        )

    def test_different(self):
        p = np.array([[0.9, 0.1], [0.1, 0.9]])
        q = p[:, ::-1]
        lock = np.zeros(2, bool)
        pub = np.array([1, 1])
        ans, _ = x.shared_map(p, q, np.array([0.5]), lock, pub)
        np.testing.assert_array_equal(ans, [0, 1])
        lock[0] = True
        ans, _ = x.shared_map(p, q, np.array([0.5]), lock, pub)
        np.testing.assert_array_equal(ans, [1, 0])

    def test_tolerance(self):
        v = np.array([[0.5 - 1.0e-13, 0.5 + 1.0e-13], [1.0, 0.0]])
        for dense in (False, True):
            ans, _ = x.shared_map(
                v, v, np.array([1.0]), np.zeros(2, bool), np.ones(2, int), dense
            )
            np.testing.assert_array_equal(ans, [0, 0])

    def test_lock(self):
        a = np.array([[1.0, 0.0], [0.8, 0.2]])
        lock = np.ones(2, bool)
        pub = np.array([1, 1])
        ans, _ = x.shared_map(a, a, np.array([0.5]), lock, pub)
        np.testing.assert_array_equal(ans, pub)

    def test_study(self):
        seed = 240366001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 1, 3, 5, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                r = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
                self.assertLessEqual(r["switching"][2], r["switching"][0])
