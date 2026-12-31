import unittest

import numpy as np
import rtm_repair_memodaydory_rainbirchtern as r


class Merged(unittest.TestCase):
    def test_exact(self):
        b = np.arange(1.0, 161.0).reshape(4, 2, 10, 2)
        b /= b.sum()
        like = np.linspace(0.03, 0.96, 40).reshape(2, 10, 2)
        coef = r.m.torch.arange(12, dtype=r.m.torch.float64).reshape(4, 3) / 10
        start = r.compress(b)
        self.assertEqual(start.size, 112)
        obs = start * like[:, r.LABEL]
        out = r.propagate(start, obs / obs.sum(), 1.0, coef)
        full = r.m.external(b, r.m.expand(like), 1.0, coef)
        np.testing.assert_allclose(out, r.compress(full), rtol=0, atol=1e-12)

    def test_requests(self):
        seed = 294166001
        coef = r.m.fit(seed + 50000, 1)[1]
        z = r.run(seed, 2, "return", True, coef, True)
        self.assertLess(z["error"], 1e-10)
        self.assertEqual(z["changes"]["discard"], 0)
        self.assertEqual(z["scores"]["memory"], z["scores"]["direct"])
