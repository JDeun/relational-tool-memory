import unittest

import numpy as np
import rtm_repair_reweigh_verify as v


class Audit(unittest.TestCase):
    def test_deletions(self):
        rng = np.random.default_rng(7275)
        for reader in range(4):
            g = rng.uniform(size=(8, 2, 170))
            g[..., 0] = 0.8
            passed = np.array([reader & 1, reader >> 1], bool)
            v.compare(v.summarize(g, passed), v.s.summarize(g, passed))

    def test_observations(self):
        data, alpha, est, _ = self.fixture()
        f = v.p.inspect(data, alpha, est)
        v.verify_paths(data, alpha, est, f)
        f["matches"][0, 0, 1, 0] *= -1
        with self.assertRaises(AssertionError):
            v.verify_paths(data, alpha, est, f)

    def fixture(self):
        # No backbone outputs or scored labels are read in this test.
        data = v.io.load(v.src.DEST, v.PINS[7270])
        alpha = v.io.load(v.p.old.orientation.fit.DEST, v.PINS[7126])["alpha"]
        estimate = v.io.load(v.p.old.cal.DEST, v.PINS[7159])["estimate"]
        return data, alpha, estimate, None
