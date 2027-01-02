import unittest

import numpy as np
import rtm_repair_memodaydory_starlingwoodlark as r
import torch


class Gating(unittest.TestCase):
    def test_initial(self):
        z = torch.zeros((4, 3), dtype=torch.float64)
        s = np.arange(1, 41, dtype=float).reshape(2, 10, 2)
        s /= s.sum()
        obs = np.ones_like(s)
        for n in range(1, 25):
            state = torch.from_numpy(s[None])
            nxt = r.step(
                state,
                torch.ones_like(state),
                torch.ones(1, dtype=torch.float64),
                n,
                z,
                True,
            )
            np.testing.assert_allclose(nxt.numpy()[0], r.c.transport(s, n, "timed"))
            np.testing.assert_allclose(
                nxt.numpy()[0], r.external(s, obs, 1, n, z.numpy())
            )

    def test_learn(self):
        seed = 282766001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        models = r.fit(seed + 50000, 1)
        self.assertTrue(models[0][1:].abs().sum() > 0)
        val = r.run(seed, 5, "again", True, w, m, r.lut.catalog(w), models)
        self.assertEqual(val["scores"]["adaptive"], val["scores"]["explicit"])
