"""Check posterior forecasts against direct sums and independent-channel replay."""

import unittest

import numpy as np
import rtm_carry_delivery_mixture as run
import rtm_carry_delivery_mixture_score as score
import torch


class Delivery(unittest.TestCase):
    def test_priors(self):
        p = run.priors()
        np.testing.assert_allclose(p[4] @ run.MASKS, 0.2, atol=1e-14)
        np.testing.assert_allclose(
            p[4] @ (run.MASKS[:, 0] * run.MASKS[:, 1]), 0.15, atol=1e-14
        )
        np.testing.assert_allclose(score.scenarios()[-1], p[-1], atol=1e-14)
        for k in [1, 2, 8, 32, 256]:
            h = run.kernel(p, k)
            np.testing.assert_allclose(h.sum(-1), 1)
            np.testing.assert_allclose(h.sum(-2), 1)

    def test_direct(self):
        steps = np.arange(5, 64, 8)
        rng = np.random.default_rng(1904)
        n = (2 ** np.searchsorted(steps, np.arange(64), side="right")).sum()
        source = np.stack((rng.uniform(-13, -9, n), rng.random(n)))
        log, p = run.tree.expand(source, steps)
        q = run.priors()
        out = run.integrate(source, steps[None], q)
        for j in [0, 25, 87, 255]:
            mass = np.exp(log[j ^ run.IDS])
            expected = (q @ (mass * p[j ^ run.IDS])) / (q @ mass)
            idx = run.indices(steps, 0, j)[0]
            np.testing.assert_allclose(out[:, idx], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            np.ptp(out[1, run.indices(steps, 0, 0)], axis=0), 0, atol=1e-12
        )

    def test_iid_channel(self):
        rng = np.random.default_rng(1905)
        steps = np.arange(4, 64, 8)
        rows = []
        for j in range(64):
            a, b = torch.from_numpy(rng.random((2, 4, 16)) / 20)
            rows.append((a, b, 1 + j % 3, 0))
        args = (
            np.full(4, 0.25),
            np.full(4, 0.25),
            rows,
            steps,
            np.full((63, 2), 0.025),
        )
        slots = np.arange(8) % 3
        source = run.tree.tree(args, slots)
        out = run.integrate(source, steps[None], run.priors())
        for j in [7, 73]:
            idx = run.indices(steps, 0, j)[0]
            for k, rate in ((0, 0), (1, 0.5), (2, 0.1), (3, 0.2)):
                ref, _ = run.tree.prior.path(
                    args, slots, run.MASKS[j], 0.05 + 0.9 * rate
                )
                np.testing.assert_allclose(out[k, idx], ref, atol=2e-12, rtol=0)
