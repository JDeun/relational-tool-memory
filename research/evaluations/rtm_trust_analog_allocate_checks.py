"""R1851–52. Check the value of inspection by direct enumeration."""

import unittest

import numpy as np
import rtm_trust_analog_allocate_score as score
import rtm_trust_analog_write_checks as example
import torch


class Choice(unittest.TestCase):
    def test_values(self):
        rng = np.random.default_rng(185201)
        for _ in range(32):
            q = rng.dirichlet(np.ones(8)).reshape(2, 2, 2)
            h, r, p, vh, vr = score.plan(q)
            for i, (mean, delta) in enumerate(((h, vh), (r, vr))):
                gain = 0.0
                for a, b, y in np.ndindex(q.shape):
                    chosen = mean[(a, b)[i]]
                    gain += q[a, b, y] * ((y - p) ** 2 - (y - chosen) ** 2)
                self.assertAlmostEqual(delta, gain)
            a, b, _, x, z = score.plan(q.swapaxes(0, 1))
            np.testing.assert_allclose([a, b], [r, h])
            np.testing.assert_allclose([x, z], [vr, vh])

    def test_no_oracle(self):
        d = example.Analog()
        d.setUp()
        code = score.run.inputs(d.pair, d.pair, d.y, d.idx, d.dist)
        x, prob, pick, hit = code
        self.assertEqual(len(x), 2)
        self.assertEqual(hit.shape, (8, 14))
        self.assertTrue(np.all((pick >= 0) & (pick < 7)))
        s = torch.randn(
            (2, 8, 14, 4),
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(185202),
        )
        ctx = score.fit.context(d.pair)
        mass = score.fit.calibrated(ctx, s).numpy()
        first = score.policy(mass, prob, hit, 0.1)
        second = score.policy(mass, prob, ~hit, 0.1)
        for k in ("current", "none", "usesCurrent"):
            np.testing.assert_array_equal(first[k], second[k])
        zero = score.fit.calibrated(ctx, s * 0).numpy()
        self.assertTrue(score.policy(zero, prob, hit, 0.1)["usesCurrent"].all())
        self.assertTrue(np.any(first["history"] != second["history"]))
