import unittest

import rtm_repair_memodaydory_redreed as t


class Mixture(unittest.TestCase):
    def test_copy(self):
        self.assertTrue(t.np.allclose(t.P.sum(1), 1))
        self.assertTrue(
            t.np.allclose(t.law(1, *t.CASES["copy"], True), t.law(0, 0, 1.0, 1.0, 1.0))
        )

    def test_stop(self):
        ok = t.np.array([[[1, 1], [0, 1]], [[1, 1], [1, 1]]], bool)
        c, cost = t.stop(ok, t.np.arange(2), t.np.array([3, 5]))
        self.assertEqual(c.tolist(), [1, -1])
        self.assertEqual(cost.tolist(), [15, 15])
