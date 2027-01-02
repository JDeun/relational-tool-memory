"""Ensure a second receipt cannot affect the first update before being revealed."""

import unittest

import numpy as np
import rtm_pair_update as update


class Update(unittest.TestCase):
    def test_visibility(self):
        rng = np.random.default_rng(834)
        p = rng.uniform(size=(32, 4, 4))
        z = rng.normal(size=p.shape)
        raw = update.fit.utility.internal.task.encode(p[:, :, None], z[:, :, None], np.ones((32, 4)))[:, :, 0]
        flags = rng.integers(2, size=(32, 4, 2)).astype(bool)
        x = update.encode(raw, flags)
        for i in (0, 1):
            flipped = flags.copy()
            flipped[..., 1 - i] ^= True
            other = update.encode(raw, flipped)
            np.testing.assert_array_equal(x[..., i, :, :], other[..., i, :, :])
            np.testing.assert_array_equal(x[..., 0, :], other[..., 0, :])
            self.assertGreater(np.abs(x[..., 1 - i, 1, :] - other[..., 1 - i, 1, :]).mean(), 0.01)
        q = raw.reshape(32, 4, 2, 4, 2)[..., [0, 2, 1, 3], :].reshape(raw.shape)
        np.testing.assert_array_equal(x, update.encode(q, flags[..., ::-1])[..., ::-1, :, :])

    def test_tie(self):
        first = np.full((8, 2), 0.5)
        loss = np.ones((8, 2, 8))
        loss[:, 0, :] = 0
        full = np.zeros((8, 8))
        scores = {"tied": np.zeros((8, 2))}
        result = update.second.expected(first, scores, loss, full)
        np.testing.assert_allclose(result["tied"], 0.25)
