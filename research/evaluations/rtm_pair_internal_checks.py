"""R815–816. Verify the paired memory interface and ablation."""

import unittest

import numpy as np
import rtm_pair_internal as internal


class Internal(unittest.TestCase):
    def test_mass(self):
        rng = np.random.default_rng(816)
        p = rng.uniform(size=(6, 4, 5, 4))
        z = rng.normal(size=p.shape)
        c = np.exp(rng.normal(size=p.shape[:2]))
        x = internal.task.encode(p, z, c)
        recovered, a, b = internal.decode(x)
        np.testing.assert_allclose(p, recovered)
        np.testing.assert_allclose(a, internal.pair.mix(p, z)[1])
        np.testing.assert_allclose(b[..., 0] / b[..., 1], a[..., 0] / a[..., 1])
        np.testing.assert_allclose(b[..., 3] / b[..., 0], (a[..., 3] / a[..., 0]) * c[..., None])
        neutral = internal.task.encode(p, z, np.ones_like(c))
        np.testing.assert_array_equal(neutral[..., :8], neutral[..., 8:])

    def test_ablated_state(self):
        rng = np.random.default_rng(817)
        train = rng.normal(size=(6, 4, 5, 16))
        y = rng.normal(size=(6, 4, 5, 4))
        off = internal.ridge(train, y, np.zeros_like(train))
        np.testing.assert_allclose(off, np.broadcast_to(off[0, 0, 0], off.shape))
        q = internal.correction(np.full(y.shape, 0.25), off)
        self.assertGreaterEqual(q.min(), 0)
        np.testing.assert_allclose(q.sum(-1), 1)
