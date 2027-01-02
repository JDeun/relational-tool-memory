import unittest

import numpy as np
import rtm_carry_online_current_pool_response_write_slopes_score as study
import torch


class Paired(unittest.TestCase):
    def test_fixed_reads(self):
        rng = np.random.default_rng(283501)
        pair = torch.from_numpy(rng.normal(size=(3, 2, 2, 8)))
        neutral = pair[:, 1, 1, 4]
        neutral.zero_()
        first = study.read.inputs(pair, 1 / 8)
        pair[:, 0, 1, 4] = 0.35
        second = study.read.inputs(pair, 1 / 8)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue((first[:, 0, 1, 4] == 1 / 8).all())
        self.assertTrue((first[:, 1, 1, 4] == -1 / 8).all())
        self.assertTrue(torch.equal(study.read.inputs(pair, 0), pair))

    def test_linear(self):
        rng = np.random.default_rng(283502)
        w = rng.uniform(-0.3, 0.3, (15, 4))
        origin = rng.uniform(-0.5, 0.5, (15, 4))
        for d in (1 / 8, 1 / 1024):
            v = np.stack([origin + w * d, origin - w * d], 1)
            np.testing.assert_allclose(
                study.slope(np.arctanh(v), d), w, atol=1e-13, rtol=0
            )

    def test_bound(self):
        rng = np.random.default_rng(283503)
        p, q = rng.uniform(size=(2, 1000))
        expected = np.maximum(abs(p**2 - q**2), abs((1 - p) ** 2 - (1 - q) ** 2))
        bound = study.limits(p, q)
        np.testing.assert_allclose(bound, expected, atol=1e-14, rtol=0)
        for y in np.linspace(0, 1, 21):
            self.assertTrue((abs((p - y) ** 2 - (q - y) ** 2) <= bound + 1e-14).all())


if __name__ == "__main__":
    unittest.main()
