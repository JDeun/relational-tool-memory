import unittest

import numpy as np
import rtm_repair_memodaydory_frostsedgechat as r
import torch


class LearnChannels(unittest.TestCase):
    def test_fixed(self):
        z = torch.zeros((4, 3), dtype=torch.float64)
        state = r.two.initial()
        signs = []
        for n in range(1, 25):
            obs = 1 + (np.arange(40).reshape(2, 10, 2) * n) % 11
            signs.append(n % 2)
            s = r.advance(state, obs, signs, z)
            np.testing.assert_allclose(s, r.two.advance(state, obs, n), atol=1e-12)
            np.testing.assert_allclose(
                s, r.external(state, obs, r.d.match(signs), n, z.numpy()), atol=1e-12
            )
            state = s

    def test_paired(self):
        seed = 285166001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        models = r.fit(seed + 50000, 1)
        self.assertFalse(torch.equal(*models))
        result = r.run(seed, 1, "again", True, w, m, r.lut.catalog(w), models)
        self.assertLess(result["error"], 1e-10)
        self.assertEqual(
            result["scores"]["learned"], result["scores"]["learned_external"]
        )
