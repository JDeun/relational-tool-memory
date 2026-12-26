"""Check the source-only channel transform."""

import unittest

import numpy as np
import rtm_trust_cause_source as source


class Source(unittest.TestCase):
    def test_identity(self):
        _, _, q, _, z = source.reader.early.read(True)
        w, v = source.transform(q, z, 0.01)
        np.testing.assert_array_equal(q, w)
        np.testing.assert_allclose(z, v, atol=1e-14, rtol=0)
        w, v = source.transform(q, z, 0.5)
        np.testing.assert_allclose(
            v[:2], np.broadcast_to(z[2], v[:2].shape), atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(w[0], w[1])

    def test_likelihood(self):
        rng = np.random.default_rng(1752)
        a = rng.random((2, 32, 4, 2))
        a /= a.sum((0, 2, 3), keepdims=True)

        def encode(r):
            j = (1 - r) * a + r * a[::-1]
            q = j.sum((2, 3))
            return q, np.concatenate([j / q[..., None, None], a.sum(0, keepdims=True)])

        q, z = encode(0.01)
        for x, y in zip(source.transform(q, z), encode(0.05), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-14, rtol=0)
