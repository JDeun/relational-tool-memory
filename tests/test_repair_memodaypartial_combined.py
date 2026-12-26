"""Independent synthetic checks. No saved outcomes are needed."""

import unittest

import numpy as np
import rtm_repair_memodaypartial_counts as slow
import rtm_repair_memodaypartial_exact as exact
import rtm_repair_memodaypartial_policy as policy
import rtm_repair_memodaypartial_score as score
from rtm_repair_memodaypartial_measure import partial


class Partial(unittest.TestCase):
    def test_integer(self):
        rows = []
        for a, b, c, d, e in np.ndindex(9, 9, 5, 5, 5):
            if a + b + 2 * (c + d + e) == 8:
                rows.append(
                    np.repeat(
                        np.arange(6, dtype=np.uint8),
                        [32 - a - b - c - d - e, a, b, c, d, e],
                    )
                )
        x = np.stack(rows)
        self.assertEqual(len(x), 105)
        for v, w in zip(policy.joint(x), exact.replay(x), strict=True):
            np.testing.assert_array_equal(v, w)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            policy.joint(np.zeros((2, 32), dtype=np.uint8))
        with self.assertRaises(ValueError):
            policy.posterior([1, 0, 0, -1, 1])
        with self.assertRaises(ValueError):
            policy.joint(np.full(32, 6, dtype=np.uint8))

    def test_site_copy(self):
        original = np.ones((10, 2, 2, 2, 32), np.int8)
        original[:, 0, :, 1] = -1
        bank = partial({"cache": original})
        for i in (0, 1):
            np.testing.assert_array_equal(
                bank["cache"][:, 1, i, 1], np.where(bank["mask"], 1, -1)
            )
        np.testing.assert_array_equal(bank["cache"][:, [0, 2]], original)

    def test_routes(self):
        old = np.ones((1, 32), np.int8)
        site = np.broadcast_to(np.repeat(np.arange(4), 2), (1, 3, 2, 4, 8))
        reply = np.ones_like(site, dtype=np.int8)
        reply[:, 1:, ..., 1] = -1
        p = np.full((1, 3, 2, 4, 32), 0.7)
        data = policy.route(old, site, reply, p)
        ix = data["indices"]
        np.testing.assert_array_equal(ix[0, :, 0], 6)
        np.testing.assert_array_equal(ix[1, :, 0], 8)
        np.testing.assert_array_equal(ix[0, :, 1:], ix[2, :, 1:])
        np.testing.assert_array_equal(ix[1, :, 1:], ix[2, :, 1:])
        np.testing.assert_array_equal(ix[0] // 3, ix[5] // 3)
        np.testing.assert_array_equal(data["tick"], 0)

    def test_contexts(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((2, 24, 3, 3, 16, 16), dtype=np.float32)
        ix = rng.integers(9, size=(6, 7, 3, 2, 4, 32), dtype=np.uint8)
        ix[..., 2:, :] = ix[..., :2, :]
        truth = rng.choice([-1, 1], (7, 2, 32))
        labels = rng.integers(2, size=(16, 16, 2))
        fast, groups = score.contexts(x, ix, truth, labels)
        np.testing.assert_array_equal(slow.contexts(x, ix, truth, labels), fast)
        np.testing.assert_allclose(
            groups.sum(-1), fast.mean(-2).sum(-1), atol=1e-12, rtol=0
        )
        ix[..., 2, 0] = (ix[..., 2, 0] + 1) % 9
        with self.assertRaises(ValueError):
            score.contexts(x, ix, truth, labels)

    def test_gates(self):
        g = np.full((2, 3, 29), 8.0)
        ci = np.ones((*g.shape, 2))
        for result in score.masks(g, ci).values():
            self.assertTrue(result.all())
        g[0, 2, 24] = -1.01
        ci[1, 1, 24, 0] = 0
        g[1, 1, 7] = -1.01
        got = score.masks(g, ci)
        self.assertFalse(got["better"].any())
        self.assertTrue(got["internal"][0])
        self.assertFalse(got["direct"][1])
