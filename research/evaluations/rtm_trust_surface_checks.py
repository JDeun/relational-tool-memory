"""Numerical partition checks against independently evaluated decisions."""

import unittest

import numpy as np
import rtm_trust_surface as s


class SurfaceTests(unittest.TestCase):
    def test_quartic_partition(self):
        rng = np.random.default_rng(1219)
        for _ in range(36):
            joint = rng.dirichlet(np.ones(32)).reshape(2, 4, 2, 2)
            threshold = 10 ** rng.uniform(-4, -1)
            pieces = s.split(joint, threshold, [(-16.0, 16.0)])
            for x in np.linspace(-16, 16, 105):
                table = joint[0] + np.exp(x) * joint[1]
                score = s.plan.policy.scores(table / table.sum())["active"]
                self.assertTrue(any(a <= x <= b for a, b in pieces[score >= threshold]))
            # Force a root at the center.
            price = s.plan.policy.scores(joint.sum(0))["active"]
            gate = s.split(joint, price, [(-16.0, 16.0)])
            self.assertTrue(
                all(
                    any(a <= 0 <= b for a, b in gate[action])
                    for action in (True, False)
                )
            )

    def test_against_full_replay(self):
        rng = np.random.default_rng(12191)
        f, p = rng.dirichlet(np.ones(7), 2)
        h = rng.uniform(0.012, 0.15, (2, 64))
        rows = []
        for t in range(64):
            x = rng.uniform(0.01, 0.16, (7, 4))
            obs = x.copy()
            if t % 2 == 0:
                obs[:, :2] = 0
            rows.append((obs, x, 1, None if t % 2 else 1))
        args = (f, p, rows, 0.05)
        schedule = dict.fromkeys(range(0, 64, 8), 1)
        archive = {
            t: int(v)
            for t, v in zip(range(0, 64, 2), rng.integers(2, size=32), strict=True)
        } | schedule
        cost = np.full((32, 9), 0.0003)
        nodes = s.expand(args, h, cost, schedule, archive)
        s.audit(nodes)
        self.assertGreater(len(nodes), 1)
        for signal in np.linspace(-1, 1, 37):
            used, z, _ = s.plan.policy.trace(
                *args,
                s.test.tilt(h, signal),
                set(schedule),
                archive.__getitem__,
                "active",
                {"active": cost},
                fixed_before=32,
            )
            s.verify(nodes, signal, list(used), z[32:, :, 1].sum(1))

    def test_precision(self):
        x = np.float32(0.057)
        self.assertAlmostEqual(
            np.exp(16 * s.applied(x.item())), float(np.exp(16 * x)), places=14
        )
        with self.assertRaises(AssertionError):
            s.applied(1 / 3)
