"""Synthetic checks of independent timing replay and the cost-per-hit rule."""

import unittest

import numpy as np
from rtm_repair_memodayloopfit_timing import audit


def fixture(boundary=False):
    rng = np.random.default_rng(71)
    indices = rng.integers(9, size=(512, 3, 2, 4, 32), dtype=np.uint8)
    indices[..., 2:, :] = indices[..., :2, :]
    site = np.arange(32)
    steps = indices[0, 1, site // 16, :, site].T.copy()
    grid = rng.normal(size=(18, 3, 3, 16, 16)).astype(np.float32)
    labels = rng.integers(2, size=(16, 16, 2)).astype(bool)
    truth = rng.choice([-1, 1], size=(512, 2, 32))
    ns = rng.integers(1, 2000, size=(5, 4, 32, 10, 3), dtype=np.int64)
    if boundary:
        labels.fill(True)
        grid.fill(1)
        grid[2, ..., :8] = -1
        grid[3, ..., :4] = -1
        ns[..., 0] = [180, 1, 100, 150, 1, 1, 1, 1, 1, 1]
        ns[..., 2] = 100
    b, s = np.divmod(steps[..., None], 3)
    ids = np.array([0, 1, 2, 3, 4, 5, 6, 9, 12, 13])
    scores = np.repeat(grid[ids, b, s, (site % 16)[:, None]][None], 5, axis=0)
    order = np.random.default_rng(974701)
    raw = {
        "steps": steps,
        "order": np.array(
            [order.permutation(10) for _ in range(640)], np.uint8
        ).reshape(5, 4, 32, 10),
        "ns": ns,
        "scores": scores,
    }
    return raw, indices, grid, truth, labels


class RefinementTiming(unittest.TestCase):
    def test_replay(self):
        raw, ix, grid, truth, labels = fixture()
        out = audit(raw, ix, grid, truth, labels, True, True)
        self.assertEqual(
            set(out),
            {
                "wallMs",
                "cpuMs",
                "p95Ms",
                "peakBytes",
                "scoreError",
                "flips",
                "restored",
                "valid",
                "hits",
                "perHitMs",
                "wins",
            },
        )
        self.assertTrue(out["valid"] and out["restored"])
        np.testing.assert_array_equal(out["scoreError"], 0)
        np.testing.assert_array_equal(out["flips"], 0)
        sides = np.r_[truth[0, 0, :16], truth[0, 1, 16:]] < 0
        desired = np.where(
            sides[:, None],
            np.tile(labels[:, :, 1], (2, 1)),
            np.tile(labels[:, :, 0], (2, 1)),
        )
        hits = ((raw["scores"][0] > 0) == desired[:, None, :]).sum((0, 1, 3))
        np.testing.assert_array_equal(out["hits"], hits, strict=True)
        ns = raw["ns"]
        for col, key in enumerate(("wallMs", "cpuMs")):
            np.testing.assert_array_equal(
                out[key], np.median(ns[..., col].sum((1, 2)), axis=0) / 1e6
            )
        np.testing.assert_array_equal(out["peakBytes"], ns[..., 2].max((0, 1, 2)))
        np.testing.assert_allclose(
            out["p95Ms"],
            np.percentile(ns[..., 0], 95, axis=(0, 1, 2)) / 1e6,
            rtol=1e-12,
        )
        np.testing.assert_array_equal(out["perHitMs"], out["wallMs"] / hits)

    def test_exact_boundary(self):
        args = fixture(True)
        raw = args[0]
        out = audit(*args, True, True)
        np.testing.assert_array_equal(out["hits"][[0, 2, 3]], [2048, 1024, 1536])
        self.assertTrue(out["wins"])
        self.assertFalse(audit(*args, True, False)["wins"])
        self.assertFalse(audit(*args, False, True)["valid"])
        for j in (2, 3):
            raw["ns"][..., j, 2] = 99
            self.assertFalse(audit(*args, True, True)["wins"])
            raw["ns"][..., j, 2] = 100
        raw["ns"][:, 0, 0, 0, 0] += 1
        self.assertFalse(audit(*args, True, True)["wins"])

    def test_grid_hits_ignore_bad_timed_scores(self):
        args = fixture(True)
        scores = args[0]["scores"]
        scores[0, 0, 0, 0, 0] *= -1
        out = audit(*args, True, True)
        self.assertFalse(out["restored"] or out["valid"] or out["wins"])
        self.assertEqual(out["hits"][0], 2048)
        self.assertEqual(out["flips"][0], 1)

    def test_invalid(self):
        args = fixture(True)
        raw, ix, grid, truth, labels = args
        for key in ("steps", "order"):
            altered = raw[key].copy()
            altered.flat[0] ^= 1
            with self.assertRaises(AssertionError):
                audit({**raw, key: altered}, *args[1:], True, True)
        for key, value in (("scores", np.nan), ("ns", 0)):
            altered = raw[key].copy()
            altered.flat[0] = value
            with self.assertRaises(ValueError):
                audit({**raw, key: altered}, *args[1:], True, True)
        for k, value in ((1, ix[1:]), (2, grid[:-1]), (3, truth * 0), (4, labels * 2)):
            wrong = list(args)
            wrong[k] = value
            with self.assertRaises(ValueError):
                audit(*wrong, True, True)
        grid[13].fill(-1)
        with self.assertRaises(ValueError):
            audit(*args, True, True)
