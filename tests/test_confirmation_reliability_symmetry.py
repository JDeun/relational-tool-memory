import json
import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_reliability_symmetry as m


class SymmetricReliability(unittest.TestCase):
    def test_relabel_and_idempotence(self):
        p = np.random.default_rng(5610).random((4, 9, 8))
        z = m.probabilities(p)
        for idx, target in ((m.E, 1 - z), (m.RQ, 1 - z), (m.BOTH, z)):
            np.testing.assert_allclose(z[..., idx], target, rtol=0, atol=1e-14)
        np.testing.assert_allclose(m.probabilities(z), z, rtol=0, atol=1e-14)
        with self.assertRaises(ValueError):
            m.probabilities(p[..., :4])

    def test_fixed_point_for_direct_and_unavailable_future(self):
        with np.load(m.source.DEST) as f:
            raw = m.base.run.read.orient(f["x"]).numpy()
        x = m.base.grid(m.base.direct(raw))
        np.testing.assert_array_equal(m.features(x), x)
        np.testing.assert_array_equal(m.features(x)[:, :, 0, ::2], x[:, :, 0, 1::2])
        np.testing.assert_array_equal(m.features(m.base.grid(raw)), 0.0)
        # Test-only rows must not determine whether the training design vanishes.
        y = m.base.grid(raw).copy()
        y[:, ~m.base.TRAIN, 0, 0, :] = 1e4
        np.testing.assert_array_equal(m.features(y), 0.0)

    def test_pythagorean_decomposition(self):
        mass, target = m.base.truth(json.loads(m.source.ref.DEST.read_text()))
        m.law(mass, target)
        p = np.random.default_rng(5611).random(mass.shape)
        z = m.probabilities(p)
        gain = ((p - target) ** 2 - (z - target) ** 2) * mass
        np.testing.assert_allclose(
            gain.sum(1), ((p - z) ** 2 * mass).sum(1), atol=1e-12, rtol=0
        )
        mass[0, 0] = 0
        with self.assertRaises(AssertionError):
            m.law(mass, target)
