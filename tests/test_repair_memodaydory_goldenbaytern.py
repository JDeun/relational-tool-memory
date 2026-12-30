import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_goldenbaytern as x


class Direction(unittest.TestCase):
    def test_two_hypotheses(self):
        p = 0.5
        q = np.array([[0.9, 0.1], [0.1, 0.9]])

        def top(z):
            return (np.array([z, 1 - z]) @ q).argmax()

        self.assertEqual(top(x.posterior(p, 0.8, 0.2)), 0)
        self.assertEqual(top(x.posterior(p, 0.2, 0.8)), 1)
        self.assertEqual(x.posterior(p, 0.3, 0.3), p)
        self.assertEqual(top(x.posterior(p, 0.3, 0.3)), top(p))

    def test_consistent(self):
        seed = 236166001
        model = x.unpack(x.train(seed)["params"])
        for k in (0, 7):
            with patch.object(x.probes, "audit", wraps=x.probes.audit) as actual:
                row = x.trial(seed + 100 * k, k, 128, model)
                self.assertEqual(actual.call_count, len(x.CONTROLS))
            a = row["counts"]
            self.assertEqual(a[0], sum(a[1:5]))
            self.assertEqual(a[5], sum(a[21:24]))
            self.assertEqual(a[5], min(a[0], row["capacity"][4]))

    def test_displace(self):
        v = np.zeros((10, 3))
        v[0, 2] = 0.1
        v[1, 1] = 0.3
        v[6, 2] = 0.4
        v[5, 1] = 0.2
        keep, extra = x.select_pairs(
            v, np.array([0, 2, 4, 9]), np.array([4.0, 2.0, 3.0, 0.3])
        )
        np.testing.assert_array_equal(keep, [True, False, True, True])
        np.testing.assert_array_equal(np.where(extra < 3)[0], [1, 5, 6])
        empty, blank = x.select_pairs(v, np.array([], int), np.array([]))
        self.assertFalse(empty.any())
        self.assertTrue((blank == 3).all())

    def test_cost(self):
        seed = 236166002
        model = x.unpack(x.train(seed)["params"])
        for arm in ("expanded", "type", "mask", "memory"):
            diag = []
            _item, t = x.episode(seed, 0, 64, *model, arm, True, trace=diag)
            self.assertEqual(len(diag), 10)
            self.assertEqual(len(t), 9)
            self.assertLessEqual(diag[5], diag[6])
