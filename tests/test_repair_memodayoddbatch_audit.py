"""Synthetic signed readouts, restoration and resource comparison boundaries."""

import unittest

import numpy as np
from rtm_repair_memodayoddbatch_audit import audit


def example():
    rng = np.random.default_rng(728)
    indices = rng.integers(9, size=(512, 3, 2, 4, 32), dtype=np.uint8)
    indices[..., 2:, :] = indices[..., :2, :]
    sites = np.arange(32)
    steps = indices[0, 1, sites // 16, :, sites].T.copy()
    grid = rng.normal(size=(15, 3, 3, 16, 16)).astype(np.float32)
    grid[..., 0] = 1e-7
    grid[..., 1] = 2.0
    b, s = np.divmod(steps[..., None], 3)
    expected = grid[np.arange(8) % 4, b, s, (sites % 16)[:, None]]
    scores = np.repeat(expected[None], 5, axis=0)
    schedule = np.random.default_rng(972601)
    order = np.array([schedule.permutation(8) for _ in range(640)], np.uint8)
    ns = np.empty((5, 4, 32, 8, 3), np.int64)
    ns[..., 0] = [100, 100, 200, 120, 90, 91, 130, 100]
    ns[..., 0] *= np.array([11, 10, 20, 9, 8])[:, None, None, None]
    ns[..., 1] = rng.integers(1, 5000, size=ns.shape[:-1])
    ns[..., 2] = [9, 11, 12, 13, 9, 10, 13, 12]
    return (
        {
            "ns": ns,
            "scores": scores,
            "steps": steps,
            "order": order.reshape(5, 4, 32, 8),
        },
        indices,
        grid,
    )


class BatchAudit(unittest.TestCase):
    def test_boundaries_and_statistics(self):
        raw, ix, grid = example()
        out = audit(raw, ix, grid)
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
                "saves",
                "direct",
            },
        )
        self.assertTrue(out["valid"] and out["restored"] and out["direct"])
        np.testing.assert_array_equal(out["saves"], [True, False, False, True])
        np.testing.assert_array_equal(out["scoreError"], 0)
        np.testing.assert_array_equal(out["flips"], 0)
        ns = raw["ns"]
        for j, key in enumerate(("wallMs", "cpuMs")):
            np.testing.assert_array_equal(
                out[key], np.median(ns[..., j].sum((1, 2)), axis=0) / 1e6
            )
        np.testing.assert_array_equal(out["peakBytes"], ns[..., 2].max((0, 1, 2)))
        # A single ns above the inclusion boundary rules out the saving.
        ns[1, 0, 0, 4, 0] += 1
        out = audit(raw, ix, grid)
        self.assertFalse(out["saves"][0] or out["direct"])
        ns[..., 0] = np.arange(1, 5121).reshape(ns.shape[:-1])
        np.testing.assert_allclose(
            audit(raw, ix, grid)["p95Ms"],
            np.percentile(ns[..., 0], 95, axis=(0, 1, 2)) / 1e6,
            rtol=1e-13,
        )

    def test_both_direct_arms_required(self):
        for j in (6, 7):
            raw, ix, grid = example()
            raw["ns"][..., j, 2] = 8
            self.assertFalse(audit(raw, ix, grid)["direct"])

    def test_restoration_and_prediction_errors(self):
        raw, ix, grid = example()
        scores = raw["scores"]
        scores[0, 0, 0, 3, 1] += 1e-5
        out = audit(raw, ix, grid)
        self.assertFalse(out["restored"] or out["valid"])
        scores[0, 2, 0, 3, 1] = scores[0, 0, 0, 3, 1]
        self.assertTrue(audit(raw, ix, grid)["valid"])
        scores[..., 5, 0] *= -1
        out = audit(raw, ix, grid)
        self.assertTrue(out["restored"])
        self.assertEqual(out["flips"][5], 640)
        self.assertFalse(out["valid"] or out["saves"].any() or out["direct"])
        scores[..., 5, 0] *= -1
        scores[..., 7, 1] += 0.001
        self.assertFalse(audit(raw, ix, grid)["valid"])

    def test_invalid_records(self):
        raw, ix, grid = example()
        for key in ("order", "steps"):
            changed = raw[key].copy()
            changed.flat[0] ^= 1
            with self.assertRaises(AssertionError):
                audit({**raw, key: changed}, ix, grid)
        for field, bad in (("scores", np.inf), ("ns", 0)):
            changed = raw[field].copy()
            changed.flat[0] = bad
            with self.assertRaises(ValueError):
                audit({**raw, field: changed}, ix, grid)
        for source, ref in ((ix[0], grid), (ix, grid[:-1]), (ix, grid.astype(float))):
            with self.assertRaises(ValueError):
                audit(raw, source, ref)
