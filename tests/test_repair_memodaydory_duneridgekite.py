import unittest

import numpy as np
import rtm_repair_memodaydory_duneridgekite as f


class TestValue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan, cls.table = f.tables()

    def test_value(self):
        for k in range(4):
            v, e = f.trial(156856001 + k, k, self.plan, self.table, 192)
            self.assertLess(e, 2e-12)
            self.assertGreaterEqual(v["memory"][0][2] / 192, 4 / 9)
            if k % 2:
                self.assertEqual(v["current"], v["memory"])

    def test_marginal(self):
        rng = np.random.default_rng(156856010)
        x = rng.random((16, 2, 6))
        pr = np.tile(np.outer(f.b.ALPHA, f.b.ALPHA).reshape(1, 9), (16, 1))
        np.testing.assert_allclose(
            f.evidence(x, pr), x[:, :, :3].sum(-1).prod(-1), rtol=1e-14
        )

    def test_neutral(self):
        rng = np.random.default_rng(156856011)
        q = rng.random((41, 2, 6))
        q[:, :, 3:] *= q[:, :, :3]
        pr = np.full((41, 9), 1 / 9)
        v, e = f.compare(
            (q, q * 0.25, q * 0.75),
            np.zeros((41, 2), int),
            rng.integers(2, size=41),
            [pr] * 3,
        )
        self.assertLess(e, 2e-12)
        self.assertEqual(v["fresh"], v["memory"])
