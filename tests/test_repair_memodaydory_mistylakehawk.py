import unittest

import numpy as np
import rtm_repair_memodaydory_mistylakehawk as r


class Lump(unittest.TestCase):
    def test_all_states(self):
        b = np.arange(1.0, 161.0).reshape(4, 2, 10, 2)
        b /= b.sum()
        rho = np.linspace(0.0, 1.0, 20).reshape(2, 10)
        like = np.linspace(0.1, 0.9, 40).reshape(2, 10, 2)
        coef = r.m.torch.zeros(4, 3, dtype=r.m.torch.float64)
        gamma = np.array([0.2, -0.3, 0.4])
        t = r.pack_state(b)
        self.assertEqual(t.size, 136)
        out, _, _ = r.propagate(t, rho, like, -1.0, coef, gamma)
        raw = r.matrix(b, rho, r.m.expand(like), -1.0, coef, gamma)
        np.testing.assert_allclose(out, r.pack_state(raw), rtol=0, atol=1e-12)

    def test_live(self):
        seed = 293366001
        coef = r.m.fit(seed + 50000, 1)[1]
        models = r.learn(seed + 60000, coef, 1)
        z = r.run(seed, 5, "again", True, coef, True, models)
        self.assertLess(z["error"], 1e-10)
        self.assertEqual(z["scores"]["memory"], z["scores"]["full"])
