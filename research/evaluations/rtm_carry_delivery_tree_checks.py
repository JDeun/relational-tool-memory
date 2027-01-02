"""R1903. Check causality, evidence and mass against elementary and scalar filters."""

import unittest

import numpy as np
import rtm_carry_delivery_tree as run
import torch


class DeliveryTree(unittest.TestCase):
    def test_prefix_and_likelihood(self):
        steps = np.arange(3, 64, 8)
        base = torch.zeros(1, 16, dtype=torch.float64)
        base[0, :2] = 0.5
        args = (
            np.ones(1),
            np.ones(1),
            [(base, base, 1, 0)] * 64,
            steps,
            np.zeros((63, 2)),
        )
        raw = run.tree(args, np.zeros(8, int))
        evidence, p = run.expand(raw, steps)
        np.testing.assert_allclose(p, 0.5)
        ids = np.arange(256)
        bits = (ids[:, None] >> np.arange(8)) & 1
        per = np.ones_like(p)
        per[:, steps] = np.where(bits, 0.05, 0.95)
        np.testing.assert_allclose(evidence, np.log(per).cumsum(1), rtol=0, atol=1e-12)
        for k, t in enumerate(steps):
            np.testing.assert_array_equal(evidence[:, :t], evidence[ids ^ (1 << k), :t])

    def test_dynamic_paths(self):
        rng = np.random.default_rng(1903)
        steps = np.arange(6, 64, 8)
        rows = []
        for j in range(64):
            a, b = torch.from_numpy(rng.random((2, 3, 16)) / 20)
            rows.append((a, b, 1 + j % 3, 0))
        args = (
            np.array([0.2, 0.3, 0.5]),
            np.array([0.4, 0.3, 0.3]),
            rows,
            steps,
            np.full((63, 2), 0.03),
        )
        slots = np.arange(8) % 3
        values = run.tree(args, slots)
        run.audit(args, slots, values, [0, 1, 87, 190, 255])
        _, p = run.expand(values, steps)
        for k, t in enumerate(steps):
            np.testing.assert_array_equal(p[:, :t], p[np.arange(256) ^ (1 << k), :t])
