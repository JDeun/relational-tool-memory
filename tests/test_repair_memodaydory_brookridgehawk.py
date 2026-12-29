import unittest

import numpy as np
import rtm_repair_memodaydory_brookridgehawk as f


class Endpoints(unittest.TestCase):
    def test_range(self):
        rng = np.random.default_rng(177356001)
        parts = rng.random((2, 500, 5))
        r = rng.random((2, 500))
        p = f.e.f.b.d.norm(f.e.c.mix(parts, r))
        scale = rng.random(500) * 0.3
        low = f.floor(parts, r, p, scale)
        for _ in range(10):
            delta = rng.uniform(-np.minimum(scale, r[0]), np.minimum(scale, r[1]))
            x = f.e.f.b.d.norm(f.e.c.mix(parts, (r[0] + delta, r[1] - delta)))
            self.assertTrue((low <= f.e.gap(x) + 1e-12).all())

    def test_tie(self):
        self.assertEqual(f.e.gap(np.ones((2, 5)))[0], 0.0)

    def test_trials(self):
        model = f.e.c.fit(177356002)
        params = f.e.i.calibrate(177356002, model, 64)
        for k in range(8):
            f.trial(177356101 + k, k, model, params, 64)
