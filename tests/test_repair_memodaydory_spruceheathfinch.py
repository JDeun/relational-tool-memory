import unittest

import numpy as np
import rtm_repair_memodaydory_spruceheathfinch as r


class Uniform(unittest.TestCase):
    def test_margin(self):
        p = np.full((10, 2), 0.05)
        obs = np.ones(5)
        h = np.eye(4)[1]
        self.assertIsNone(r.certify(p, obs, h, np.full(6, 0.5)))
        self.assertEqual(r.certify(p, obs, h, np.full(6, 0.49)), 1)

    def test_path(self):
        seed = 274766001
        weights, _ = r.f.develop(seed + 30000, 1)
        model = r.b.reader(seed + 40000, weights, 1)
        params = r.j.h.fit(seed)
        _, pair, _ = r.start(params, 1)
        self.assertEqual(sum(v.size for v in pair) * 4, 3 * r.expand(pair).size)
        report = r.trial(seed, 5, "return", True, params, weights, model)
        self.assertEqual(report["scores"]["memory"], report["scores"]["fixed_reader"])
