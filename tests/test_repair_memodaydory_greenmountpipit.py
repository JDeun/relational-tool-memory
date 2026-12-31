import unittest

import numpy as np
import rtm_repair_memodaydory_greenmountpipit as r


class Channels(unittest.TestCase):
    def test_hazard(self):
        s = r.initial()
        z = r.reference()
        for n in range(1, 25):
            obs = np.ones((2, 10, 2))
            s = r.advance(s, obs, n)
            z = r.full_step(z, obs, n)
            self.assertAlmostEqual(s.sum(), 1.0)
            expected = 0.15 * np.clip(n - 5, 0, 5) - 0.1 * np.clip(n - 14, 0, 5)
            self.assertAlmostEqual(s[1].sum(), expected)
            np.testing.assert_allclose(s.sum(0), r.project(z))
        s = r.initial()
        z = r.reference()
        for n in range(1, 25):
            obs = 1 + (np.arange(40).reshape(2, 10, 2) * n) % 11
            s = r.advance(s, obs, n)
            z = r.full_step(z, obs, n)
            np.testing.assert_allclose(s.sum(0), r.project(z), atol=1e-13)

    def test_paired(self):
        seed = 284766001
        w, _ = r.f.develop(seed + 30000, 1)
        m = r.b.reader(seed + 40000, w, 1)
        models = r.d.fit(seed + 50000, 1)
        result = r.run(seed, 1, "return", True, w, m, r.lut.catalog(w), models)
        self.assertLess(result["error"], 1e-10)
        self.assertEqual(
            result["scores"]["learned"], result["scores"]["learned_external"]
        )
