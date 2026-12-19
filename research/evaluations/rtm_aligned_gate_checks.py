"""Directional evidence tests."""

import unittest

import numpy as np
import rtm_aligned_gate as gate


class GateTests(unittest.TestCase):
    def test_ratio(self):
        before = np.tile([0.5, 0.25, 0.25], (2, 6, 1))
        now = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.5, 0.125, 0.375],
                [0.5, 0.375, 0.125],
                [1.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.0, 1.0, 0.0],
            ]
        )
        h, c = gate.signal(before, np.broadcast_to(now, before.shape))
        np.testing.assert_array_equal(h[0], [0, 0.5, -0.5, 0, 0, -1])
        np.testing.assert_array_equal(h, c)
        np.testing.assert_array_equal(gate.signal(before, before)[0], 0)
        np.testing.assert_array_equal(gate.signal(before, now[:, [0, 2, 1]])[0], -h)

    def test_relative_evidence(self):
        before = np.array([[1.0, 0.0, 0.0], [0.2, 0.2, 0.6], [0.1, 0.6, 0.3]])
        now = np.array([[1.0, 0.0, 0.0], [0.25, 0.25, 0.5], [0.4, 0.35, 0.25]])
        h, c = gate.signal(before, now)
        self.assertTrue(h[1] < 0 < c[1])
        self.assertTrue(c[2] < 0 < h[2])
        np.testing.assert_allclose(h, [0, -0.2, 3 / 17])

    def test_projection_and_removal(self):
        h = np.array([0.0, 0.5, -0.5, 1.0, -1.0])
        p = np.full_like(h, 0.5)
        np.testing.assert_allclose(
            gate.gate(p, h, p - 0.4, p + 0.2), [0.5, 0.3, 0.6, 0.1, 0.7]
        )
        np.testing.assert_array_equal(gate.gate(p, h, p, p), p)
        np.testing.assert_allclose(
            gate.gate(p, h, p - 0.4, p + 0.2), gate.gate(p, -h, p + 0.2, p - 0.4)
        )
