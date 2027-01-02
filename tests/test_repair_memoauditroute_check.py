"""Synthetic paired gains for the independent source-reliability audit."""

import unittest

import numpy as np
from rtm_repair_memoauditroute_check import check


def fixture(seed):
    rng = np.random.default_rng(311)
    group = np.concatenate([rng.permutation(256) % 16 for _ in range(32)])
    stream = np.arange(8192) // 256
    hits = np.zeros((2, 8192, 5, 26), np.uint8)
    hits[:, :, :, 0] = [7, 6, 4, 5, 3]
    hits[:, :, :, 1] = [2, 7, 7, 7, 7]
    # Two direct systems win on opposite cells, each using a different policy.
    match = (stream % 2) == (group % 2)
    hits[:, :, 1, 2] = np.where(match, 5, 1)
    hits[:, :, 4, 25] = np.where(match, 1, 5)
    # The first model gains only on a single family against the recent-four
    # policy. The point gain clears 0.5%, but the lower bound is exactly zero.
    hits[0, :, 4, 0] = 7 - (group == 8)
    # The second passes the strategy gate but ties another direct decision.
    hits[1, :, 2, 12] = 7
    delta = np.array([[1, 3, 2, 1 / 16, 5, 4], [1, 3, 2, 4, 5, 0]]) / 7
    interval = np.repeat(delta[..., None], 2, axis=-1)
    rng = np.random.default_rng(seed)
    s = rng.integers(32, size=(4096, 32))
    g = rng.integers(8, size=(4096, 2, 8))
    g[:, 1] += 8
    paired = (s[:, :, None] % 2) == (g.reshape(4096, 1, 16) % 2)
    share = paired.mean(axis=(1, 2))
    best = 1 + 4 * np.maximum(share, 1 - share)
    interval[0, 5] = np.quantile((7 - best) / 7, [0.025, 0.975])
    interval[0, 3] = np.quantile((g == 8).mean(axis=(1, 2)) / 7, [0.025, 0.975])
    score = {
        "counts": hits.astype(np.int64).sum(axis=1),
        "delta": delta,
        "interval": interval,
        "improved": np.array([False, True]),
        "internal": np.array([True, False]),
        "extra": 99,
    }
    return hits, group, seed, score


class TestAuditRouteCheck(unittest.TestCase):
    def test_both_environments_and_independent_gates(self):
        for seed in (819704, 819705):
            args = fixture(seed)
            verified = check(*args)
            self.assertEqual(set(verified), set(args[-1]) - {"extra"})
            for name, expected in verified.items():
                np.testing.assert_allclose(expected, args[-1][name], atol=1e-14, rtol=0)
            self.assertGreater(verified["delta"][0, 3], 0.005)
            self.assertEqual(verified["interval"][0, 3, 0], 0)
            self.assertLess(verified["interval"][0, 5, 0], verified["delta"][0, 5])

    def test_thresholds(self):
        # Distribute small integer gains across many cells. The bootstrap
        # lower bounds remain positive on opposite sides of each threshold.
        seed = 819705
        group = np.tile(np.repeat(np.arange(16), 16), 32)
        hits = np.zeros((2, 8192, 5, 26), int)
        hits[:, :, 0, 0] = 7
        hits[:, :, 4, 25] = 7
        gains = np.array(
            [[573, 574, 287, 287, 574, 574], [574, 574, 286, 287, 574, 573]]
        )
        rng = np.random.default_rng(seed)
        streams = rng.integers(32, size=(4096, 32))
        groups = rng.integers(8, size=(4096, 2, 8))
        groups[:, 1] += 8
        cells = 16 * streams[:, :, None] + groups.reshape(4096, 1, 16)
        band = np.empty((2, 6, 2))
        for model in range(2):
            for j, count in enumerate(gains[model]):
                arm, reader = [(1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (4, 25)][j]
                hits[model, :, arm, reader] = 7
                which = (np.arange(count) * 173) % 512
                rows = 16 * which + np.arange(count) // 512
                hits[model, rows, arm, reader] -= 1
                pooled = np.bincount(which, minlength=512)[cells].sum(axis=(1, 2))
                band[model, j] = np.quantile(pooled / 57344, [0.025, 0.975])
        score = {
            "counts": hits.sum(1),
            "delta": gains / 57344,
            "interval": band,
            "improved": np.array([False, False]),
            "internal": np.array([True, False]),
        }
        self.assertTrue((band[..., 0] > 0).all())
        check(hits, group, seed, score)

    def test_corruption(self):
        hits, group, seed, score = fixture(819704)
        for key in score.keys() - {"extra"}:
            bad = score[key].copy()
            if bad.dtype.kind == "b":
                bad[0] = not bad[0]
            else:
                bad.flat[-1] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check(hits, group, seed, {**score, key: bad})

    def test_unbalanced_stream_and_bad_inputs(self):
        hits, group, seed, score = fixture(819704)
        changed = group.copy()
        j = np.flatnonzero(group[256:512] != group[0])[0] + 256
        changed[[0, j]] = changed[[j, 0]]
        for bad in (changed, group + 1, group.astype(float)):
            with self.assertRaises(ValueError):
                check(hits, bad, seed, score)
        with self.assertRaises(ValueError):
            check(hits, group, 42, score)
        hits[0, 0, 0, 0] = 8
        with self.assertRaises(ValueError):
            check(hits, group, seed, score)
