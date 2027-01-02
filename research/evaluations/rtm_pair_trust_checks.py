"""Regression checks for subset identities, withdrawal, and source exchange."""

import unittest

import numpy as np
import rtm_pair_trust as pair


class Pair(unittest.TestCase):
    def test_panel(self):
        x = np.arange(3 * 9 * 2 * 7).reshape(3, 9, 2, 7)
        p, z, _, _ = pair.panel({"trace": x, "labels": np.zeros((3, 7)), "novel": [True, False, True]})
        self.assertEqual(p.shape, (3, 4, 7, 4))
        for i, (a, b) in enumerate(pair.PAIRS):
            for j, history in enumerate([(-1, -1), (a, -1), (-1, b), (a, b)]):
                lane = pair.LANES.index(history)
                np.testing.assert_array_equal(p[:, i, :, j], x[:, lane, 0])
                np.testing.assert_array_equal(z[:, i, :, j], x[:, lane, 1])

    def test_withdrawal(self):
        rng = np.random.default_rng(814)
        p = rng.random((2, 4, 8, 4))
        z = rng.normal(size=p.shape)
        pred, w = pair.mix(p, z - 1234)
        np.testing.assert_allclose(pair.mix(p, z)[0], pred)
        np.testing.assert_allclose(pair.mix(p, z * 0)[0], p.mean(-1))
        first = pair.mix(p[..., :2], z[..., :2])[0]
        np.testing.assert_allclose((w[..., :2] * p[..., :2]).sum(-1) / w[..., :2].sum(-1), first)
        z[..., 2:] += 8
        self.assertGreater(float(np.abs(pair.mix(p, z)[0] - pred).mean()), 0.01)
        np.testing.assert_array_equal(first, pair.mix(p[..., :2], z[..., :2])[0])

    def test_reference(self):
        p = np.zeros((1, 4, 8, 4))
        for i, index in enumerate([3, 1, 2, 0]):
            p[:, i, :, index] = 1
        losses, _ = pair.losses(p, p * 0, np.ones((1, 1, 8)))
        self.assertEqual(float(losses["reference"].mean()), 0)
        self.assertEqual(float(losses["dynamic"].mean()), 0.75**2)
        self.assertEqual(float(losses["single"].mean()), 0.625)
