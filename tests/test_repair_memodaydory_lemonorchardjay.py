import unittest

import numpy as np
import rtm_repair_memodaydory_lemonorchardjay as l


class Likelihood(unittest.TestCase):
    def test_flow(self):
        rng = np.random.default_rng(264766001)
        s = l.start()
        full = l.start(True)
        signs = []
        for n in range(24):
            signs.append(int(rng.integers(2)))
            ev = rng.uniform(0.03, 0.97, size=2)
            s, prob = l.advance(s, ev, signs)
            full, direct = l.advance(full, ev, signs, True)
            np.testing.assert_allclose(prob, direct, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                s, np.stack([l.u.compress(t, n + 1) for t in full]), rtol=0, atol=1e-12
            )

    def test_exchange(self):
        signs = []
        rates = l.RATES[:, ::-1]
        x = y = l.start()
        for i in range(24):
            signs.append(int(i % 3 == 0))
            x, p = l.advance(x, np.array([0.32, 0.19]), signs)
            y, q = l.advance(y, np.array([0.32, 0.19]), signs, rates=rates)
            np.testing.assert_allclose(p, q, rtol=0, atol=1e-12)
