import unittest

import numpy as np
import rtm_repair_memodaydory_dustygrovejay as r
import torch


class Dynamic(unittest.TestCase):
    def test_same_transition(self):
        b = r.m.initial()
        obs = np.linspace(0.05, 0.95, 160).reshape(b.shape)
        rho = np.full((2, 10), 0.31)
        c = torch.arange(12, dtype=torch.float64).reshape(4, 3) / 10
        g = np.array([-0.12, 0.02, 0.23])
        for blind in (True, False):
            actual = r.advance(b, rho, obs, -1.0, c, g, blind)[0]
            expect = r.step(
                *(torch.from_numpy(a[None]) for a in (b, rho, obs)),
                torch.tensor([-1.0], dtype=torch.float64),
                c,
                torch.from_numpy(g),
                blind,
            )[0]
            np.testing.assert_allclose(actual, expect[0].numpy(), rtol=0, atol=1e-12)

    def test_learnt(self):
        seed = 292766001
        coef = r.m.fit(seed + 50000, 1)[1]
        models = r.learn(seed + 60000, coef, 1)
        z = r.run(seed, 1, "return", True, coef, True, models)
        self.assertEqual(len(models[0][1]), 48)
        self.assertEqual(z["scores"]["direct"], z["scores"]["memory"])
        self.assertGreater(max(z["movement"]), 0.0)
