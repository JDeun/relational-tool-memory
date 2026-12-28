import unittest

import numpy as np
import rtm_repair_memodaydory_twilightauk as r
import torch


class Write(unittest.TestCase):
    def test_read(self):
        s = torch.arange(96, dtype=torch.float64).reshape(4, 4, 3, 2)
        q = s[:, :, :, 0]
        y = r.w.read(s, q).numpy()
        target = np.array([0.15, -0.5])
        old = s.clone()
        np.testing.assert_allclose(
            r.read(s, q, y, target), np.broadcast_to(target, (4, 4, 2)), atol=1.0e-10
        )
        self.assertTrue(torch.equal(s, old))

    def test_switch(self):
        par = {"route": [0.6, 0.0, 0.0, 1.0]}
        ctx = (1, 2, np.array([0.4, 0.5]))
        self.assertEqual(r.route(ctx, par, "external")[0], 2)
        self.assertEqual(r.route(ctx, par, "no_recent")[0], 1)
        self.assertEqual(r.route(ctx, par, "forget")[0], 0)

    def test_one_posterior(self):
        obs = r.g.f.S.copy()
        p = r.UNIFORM
        got = r.e.live.predict(p[None], 0.63, obs, {"eps": 0.08}, True)
        np.testing.assert_allclose(got, np.full((16, 16), 1 / 16))
