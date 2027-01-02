"""Timing invariants with simulated clocks and a frozen reference decision bank."""

import unittest

import numpy as np
import rtm_repair_memodaypaircost_measure as m
import rtm_repair_memodaypaircost_score as s
import rtm_repair_memodaypaircost_verify as v


def fixture():
    order = m.schedule()
    policy = m.source.read(9146)
    ref = (
        policy["scores"][0, [0, 6, 1, 7]]
        .reshape(4, 2, 32, 2, 4)
        .transpose(2, 0, 1, 3, 4)
    )
    ticks = np.empty((32, 4, 2, 2), np.int64)
    elapsed = 100
    for i, *arms in order.tolist():
        for a in arms:
            ticks[i, a] = [
                [elapsed, elapsed + 10_000_000 * (a + 1)],
                [2 * elapsed, 2 * elapsed + 16_000_000 * (a + 1)],
            ]
            elapsed += 50_000_000
    tokens = np.full((32, 4), 320)
    return policy, {
        "order": order,
        "scores": ref.copy(),
        "ticks": ticks,
        "tokens": tokens,
        "blocks": np.tile([18, 16, 17, 17], (32, 1)),
        "clone": tokens * [4096, 0, 0, 0],
        "start": np.array([2, 3, 4]),
        "load": np.array(1),
        "peak": np.array(10**9),
        "bytes": np.array([104992, 55824, 49168, 55824]),
    }


class TimingTest(unittest.TestCase):
    def test_clock_scope(self):
        p, x = fixture()
        score = s.grade(x, p, m.source.labels())
        self.assertTrue(v.check(x, p, m.source.labels(), score)["reproduced"])
        np.testing.assert_allclose(
            score["p95"], np.arange(1, 5)[:, None] * [10.0, 16.0]
        )
        np.testing.assert_allclose(
            score["seconds"], np.arange(1, 5)[:, None] * [0.32, 0.512]
        )
        np.testing.assert_array_equal(
            score["hits"], m.source.read(9147)["hits"][0, [0, 6, 1, 7]]
        )

    def test_divergent_action(self):
        p, x = fixture()
        x["scores"][0, 1, 0, 1, 0] *= -1
        with self.assertRaises(ValueError):
            s.grade(x, p, m.source.labels())

    def test_tampering(self):
        p, x = fixture()
        score = s.grade(x, p, m.source.labels())
        for k in ("bytes", "order", "blocks", "clone", "tokens", "ticks"):
            changed = x[k].copy()
            changed.flat[0] = -1
            with self.subTest(key=k), self.assertRaises((AssertionError, ValueError)):
                v.check(x | {k: changed}, p, m.source.labels(), score)

    def test_prepared_sizes(self):
        p, x = fixture()
        models, sizes, _ = m.prepare(m.source.read(9144))
        np.testing.assert_array_equal(sizes, x["bytes"])
        np.testing.assert_array_equal(models[0].relation.numpy(), p["direction"][0])
