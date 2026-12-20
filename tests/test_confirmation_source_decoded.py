import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_decoded as d


class DecodedTest(unittest.TestCase):
    def test_affine_replay(self):
        rng = np.random.default_rng(44)
        features = rng.normal(size=(2673, 8))
        pairs = np.stack(
            (rng.integers(2673, size=(64, 128)), rng.integers(257, size=(64, 128))),
            axis=-1,
        )
        rates = np.tile([0.2, 0.4], (64, 1))
        beta, center, scale, _ = d.decode.decoder(features, d.GRID, pairs)
        w, t, _ = d.readout(features, pairs, rates, beta)
        for j in (0, 9, 63):
            f = np.zeros_like(features)
            f[:, :3] = features @ beta[j, :8] + beta[j, 8]
            expected = d.white.fit(f, pairs, rates)[0][j]
            np.testing.assert_allclose(t[j], expected, atol=1e-10, rtol=0)
        mass = np.full(2673, 1 / 2673)
        m, e = d.audit(features, w, t, beta, center, scale, mass)
        self.assertTrue((e < 1e-12).all())
        self.assertEqual(m.shape, (64, 3))
        w[1, -1] += 0.01
        with self.assertRaises(ArithmeticError):
            d.audit(features, w, t, beta, center, scale, mass)

    def test_gates(self):
        s = np.ones((4, 12, 3))
        s[:, 0, :2] = 0.2
        s[0, 8, 0] = 0.20005
        s[1, 11, 1] = 0.2
        s[2, 6, 1] = 0.19
        m = np.full((4, 8, 3), 0.01)
        m[3, 0, 2] = 0.011
        flags, _, _ = d.gates(s, m)
        np.testing.assert_array_equal(
            flags, [[1, 0, 0], [1, 1, 0], [1, 1, 0], [0, 1, 1]]
        )
