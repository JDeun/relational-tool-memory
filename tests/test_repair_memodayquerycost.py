"""Synthetic checks with separate process clocks and nonuniform request sizes."""

import unittest

import numpy as np
import rtm_repair_memodayquerycost_measure as data
from rtm_repair_memodayquerycost_score import grade
from rtm_repair_memodayquerycost_verify import check


def fixture():
    order, single, arms = data.schedule()
    ticks = np.empty((32, 4, 3, 2, 2), np.int64)
    wall = 10**15
    for g, seq in enumerate(arms):
        for a in seq:
            cpu = 0
            for pos, i in enumerate(order[g]):
                for j in (0, 1, 2) if pos % 2 == 0 else (2, 0, 1):
                    dt = (90 if a == 0 else 100) * (3 if j == 2 else j + 1) * 10**6
                    ticks[i, a, j] = [[wall, wall + dt], [cpu, cpu + 2 * dt]]
                    wall += dt + 1
                    cpu += 2 * dt + 1
    tokens = np.tile([41, 45, 333], (32, 4, 1))
    padded = tokens.copy()
    padded[:, :, 2] = 384
    clone = np.zeros_like(padded)
    clone[:, 0] = padded[:, 0] * 8192
    times = np.full((4, 4), 117)
    full = np.ones((1, 9, 2, 64, 4))
    full[:, :, :, 1::2] = -1
    policy = {"scores": full, "direction": np.ones((1, 2, 64))}
    labels = (full[0, 0, 0] > 0).astype(int)
    raw = {
        "order": order,
        "single": single,
        "arms": arms,
        "ticks": ticks,
        "tokens": tokens,
        "padded": padded,
        "clone": clone,
        "scores": np.tile([1, -1] + [1] * 4 + [-1] * 4, (32, 4, 1)).astype(float),
        "peak": np.full((4, 4, 3), 10000),
        "load": times,
        "setup": times,
        "bytes": np.tile([55824, 55824, 49168, 55824], (4, 1)),
    }
    return raw, policy, labels


class QueryCost(unittest.TestCase):
    def test_two_sizes_and_process_clocks(self):
        args = fixture()
        obs = grade(*args)
        self.assertTrue(check(*args, obs)["passed"].all())
        np.testing.assert_array_equal(obs["p95"][:, 0, 0], [180, 270])
        np.testing.assert_allclose(obs["ratio"], 10 / 9)
        self.assertEqual(obs["hits"][0, 1], 64)
        self.assertEqual(obs["hits"][1, 1], 256)

    def test_mismatches_and_memory(self):
        raw, p, y = fixture()
        raw["scores"][7, 0, 0] = -1
        raw["peak"][:, 0, -1] = 10501
        s = grade(raw, p, y)
        self.assertFalse(check(raw, p, y, s)["passed"].any())
        self.assertEqual(s["mismatch"].sum(), 1)
        self.assertEqual(s["hits"][0, 0], 63)
        raw["peak"][:, 0, -1] = 10500
        s = grade(raw, p, y)
        self.assertTrue(s["passed"][1].all())
        self.assertFalse(s["passed"][0].any())

    def test_decline_tampering(self):
        for key in ("ticks", "clone", "tokens", "single", "bytes", "arms"):
            args = fixture()
            s = grade(*args)
            args[0][key].flat[0] += 1 if key != "ticks" else 10**14
            with self.assertRaises(ValueError):
                check(*args, s)
        args = fixture()
        s = grade(*args)
        s["ci"][0, 0, 0, 0] += 0.1
        with self.assertRaises(AssertionError):
            check(*args, s)
