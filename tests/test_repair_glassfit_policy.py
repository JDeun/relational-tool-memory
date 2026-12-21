import unittest

import numpy as np
import rtm_repair_glassfit_policy as p


class Decoder(unittest.TestCase):
    def test_soft(self):
        rng = np.random.default_rng(524)
        x = rng.uniform(-1, 1, (24, 2))
        role = rng.choice([-1, 1], 24)
        d = rng.choice([-1, 1], 24)
        for h in (-1, -0.9, 0, 0.175, 1):
            ref = 0.0
            for u in (-1, 1):
                for v in (-1, 1):
                    y = np.array([u, v])
                    ref += ((1 + x * y) / 2).prod(1) * p.prior.old.judge(y, role, d, h)
            np.testing.assert_allclose(ref, p.soft(x, role, d, h), atol=1e-14, rtol=0)

    def test_exclusion(self):
        pair = p.prior.src.keys()[0]
        mask = p.split(pair)
        for i, row in enumerate(mask):
            self.assertEqual(row.tolist(), [set(a).isdisjoint(pair[i]) for a in pair])
        data = np.random.default_rng(71).normal(size=(2, 3, 1024, 2))
        weights, _ = p.decode(data, mask)
        data[:, :, np.repeat(~mask[0], 16)] += 17
        after, _ = p.decode(data, mask)
        np.testing.assert_array_equal(weights[:, :, :, 0], after[:, :, :, 0])

    def test_missing_channel(self):
        with self.assertRaises(ValueError):
            p.fit(np.zeros((6, 2)), np.ones((6, 2)))
