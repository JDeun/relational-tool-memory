import unittest

import rtm_repair_memodaydory_silverelmtern as t


class Move(unittest.TestCase):
    def test_unidentified(self):
        x = t.np.array([0.1, 0.8])
        w = t.posterior(x, x, t.np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]))
        t.np.testing.assert_allclose(w, 1 / 3)

    def test_reversal(self):
        x = t.np.full(20, 0.1)
        self.assertGreater(t.posterior(x, 1 - x, t.np.array([[0.0], [1.0]]))[1], 0.99)

    def test_replay(self):
        trained = t.b.a.c.fit(179556001)
        params = t.b.training(179556001, trained[0], 2048)
        for k in range(8):
            r = t.trial(179556101 + k, k, trained, params, 64)
            self.assertLess(r["error"], 2e-12)
