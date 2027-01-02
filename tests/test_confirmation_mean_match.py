import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_mean_match as m


class MatchedRates(unittest.TestCase):
    def test_saturation_and_zero_mass(self):
        x = np.array([0.0, 0.2, 0.8, 1.0])
        w = np.array([0.0, 1.0, 2.0, 4.0])
        for target in [0.0, 0.17, 0.56, 0.98, 1.0]:
            t = m.shift(x, w, target)
            self.assertAlmostEqual(
                np.average(np.clip(x + t, 0, 1), weights=w), target, places=12
            )
        for z in (w * 0, -w, np.full(4, np.nan)):
            with self.assertRaises(ValueError):
                m.shift(x, z, 0.5)

    def test_separate_and_global(self):
        rng = np.random.default_rng(5589)
        phase = (np.arange(103) % 3) == 1
        x = rng.random((3, 3, len(phase)))
        x[0][:, phase] *= 0.16
        w = rng.random(x.shape[1:])
        w[:, 1] = 0
        params = m.calibrate([(x, w, phase)])
        out = m.apply(x, phase, params)
        np.testing.assert_array_equal(out[[0, 7, 8]], x)
        self.assertTrue(((0 <= out) & (out <= 1)).all())
        for mask, n in [(phase, 4), (~phase, 4), (phase | ~phase, 7)]:
            mean = np.average(out[:n, :, mask], axis=(1, 2), weights=w[:, mask])
            np.testing.assert_allclose(mean, mean[0], rtol=0, atol=1e-12)
        self.assertTrue(out[3][:, phase].max() < out[3][:, ~phase].min())
        self.assertAlmostEqual(out[6].std(), 0)

    def test_family_and_guards(self):
        sh = len(m.NAMES)
        x = np.zeros((4, 2, 2, 2, 4, sh))
        z = np.zeros((2, 2, 2, 6, sh))
        x[..., 0] = 1
        z[..., 1] = 1
        r = m.comparisons(x, z)
        self.assertTrue(r["selection"])
        self.assertEqual(r["worseThan"][1], 40)
        x[..., 0, 0] = 9
        x[..., 1:, 0] = -1
        r = m.comparisons(x, z)
        self.assertFalse(r["selection"])
        self.assertEqual(r["excluding"][0][0], -1)
