import unittest

import rtm_repair_memodaydory_greenbankthrush as t


class Grid(unittest.TestCase):
    def test_missing(self):
        x = t.np.full(25, 0.8)
        mean = t.infer(t.np.zeros(25), x, 1 - x) @ t.GRID
        self.assertAlmostEqual(mean[1], 0.5)
        self.assertLess(mean[0], 0.1)

    def test_reflect(self):
        x = t.np.full(48, 0.2)
        flags = t.np.arange(48) % 2
        t.np.testing.assert_allclose(
            t.infer(flags, x, 1 - x), t.infer(flags, 1 - x, x)[:, ::-1]
        )

    def test_replay(self):
        trained = t.b.a.c.fit(179756001)
        params = t.b.training(179756001, trained[0], 2048)
        for k in range(8):
            r = t.trial(179756101 + k, k, trained, params, 64)
            self.assertLess(r["error"], 2e-12)
