"""Small output trajectories and transition geometry, no tool inputs."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_orbit_study as study


@unittest.skipIf(torch is None, "requires torch")
class OrbitTests(unittest.TestCase):
    def test_symmetric_contrast(self):
        r = np.random.default_rng(989105)
        h = r.normal(size=(7, 8, 16, 13)).astype(np.float32)
        y = r.integers(2, size=(8, 16)).astype(bool)
        w = study.train.fit(h, y)
        p, x = np.split(h[0, 0], 2)
        e = np.where(y[0, :8], 1, -1)
        pred = study.worker.signals(p, x, e, w)
        perm = np.arange(8) ^ 1
        other = study.worker.signals(p[perm], x[perm], e[perm], w)
        for k in (
            "orthogonal",
            "delta",
            "selected",
            "d",
            "m",
            "b",
            "a",
            "t",
            "linearDelta",
        ):
            np.testing.assert_allclose(pred[k][perm], other[k], rtol=1e-8, atol=1e-8)
        np.testing.assert_array_equal(
            pred["orthogonal"][::2], -pred["orthogonal"][1::2]
        )
        for k in ("delta", "bad_delta", "single_delta", "linearDelta"):
            self.assertTrue(
                (
                    np.linalg.norm(pred[k], axis=1)
                    <= 0.0500001 * np.linalg.norm(x, axis=1)
                ).all()
            )

    def test_actual_vs_virtual(self):
        x = np.zeros((8, 8), bool)
        arms = {k: x.copy() for k in study.worker.ARMS}
        raw = {
            k: np.zeros((8, 8, 3), np.float32)
            for k in ("h16", "h17", "erase", "delta", "positive", "reapply")
        }
        raw.update(
            {k: x.copy() for k in ("selected", "bad_selected", "single_selected")}
        )
        arms["positive"][0, 1] = True
        arms["linear"][0, 1] = True
        truth = arms["positive"].copy()
        result = study.compare(arms, truth, raw)
        self.assertEqual(result["virtualDifference"], 1)
        self.assertEqual(result["linearDifference"], 0)
        self.assertEqual(result["repaired"], 1)
        self.assertEqual(result["lost"], 0)
        self.assertEqual(result["gainUnmatchedByListedScalars"], 1)
