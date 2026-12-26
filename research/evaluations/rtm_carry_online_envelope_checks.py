"""Vertex enumeration and same-check censoring of ground-truth phases."""

import itertools
import unittest

import numpy as np
import rtm_carry_online_envelope as study


class RecoveryEnvelope(unittest.TestCase):
    def test_vertices(self):
        rng = np.random.default_rng(2116)
        p = rng.dirichlet(np.ones(10), size=(3, 2, 64))
        m = p[..., :8].copy()
        m[..., 3] = 0
        h = m * rng.random(m.shape)
        keep = h.sum(-1) + (1 - m.sum(-1)) * rng.random(m.shape[:-1])
        steps = np.tile(np.arange(2, 64, 8), (3, 1))
        common_lo, common_hi, lo, hi = study.extrema(m, h, keep, steps)
        for i, times in enumerate(steps):
            for t in range(64):
                n = np.searchsorted(times, t, side="right")
                change = np.expm1(list(itertools.product([-1.0, 1.0], repeat=n)))
                choices = (keep[i, :, t] + change @ h[i, :, t, :n].T) / (
                    1 + change @ m[i, :, t, :n].T
                )
                endpoints = choices[[0, -1]]
                for out, want in (
                    (common_lo, endpoints.min(0)),
                    (common_hi, endpoints.max(0)),
                    (lo, choices.min(0)),
                    (hi, choices.max(0)),
                ):
                    np.testing.assert_allclose(out[i, :, t], want, rtol=0, atol=1e-10)

    def test_phase_censoring(self):
        t = np.arange(2, 64, 8)[None]
        m = np.ones((1, 1, 64, 8)) * 0.1
        p = np.full((1, 1, 64), 0.6)
        phase = np.arange(64)[None] >= 13
        q, up, down = study.replay(m, m * 0.7, p, t, phase)
        np.testing.assert_array_equal(q[..., :18], down[..., :18])
        np.testing.assert_array_equal(q[..., 18:], up[..., 18:])
        np.testing.assert_array_equal(q[..., :2], p[..., :2])
        self.assertGreater(up[..., 16].item(), down[..., 16].item())
