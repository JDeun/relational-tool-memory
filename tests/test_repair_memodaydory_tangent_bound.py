"""Independent hand examples for the cap support and work certificate."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tangent_bound as study


@unittest.skipIf(torch is None, "requires torch")
class ExitBounds(unittest.TestCase):
    def test_plane_normal(self):
        w = np.eye(8)[0]
        c = np.eye(8)[1:3].copy()
        u = study.supports(c, w, 0.25)
        self.assertTrue(np.all(study.length(u) <= 1))
        d = w - 0.25 * u
        upper = (d * c).sum(axis=-1) + study.length(d) * 0.246
        self.assertTrue((upper[1] > 0).all())
        self.assertTrue((upper[2] < 0).all())
        self.assertTrue(np.all(study.length(study.supports(np.eye(8), w, 2)) <= 1))
        with self.assertRaises(ValueError):
            study.supports(c, w, -0.25)

    def test_projection_inequality(self):
        rng = np.random.default_rng(99)
        c = rng.standard_normal((16, 8))
        for bias in (-0.21, 0.19):
            w = rng.standard_normal(8)
            for s in (-1, 1):
                t = 0.25 - s * bias
                u = study.supports(c, s * w, t)
                n = s * w - t * u
                for x in (rng.standard_normal(c.shape), np.zeros_like(c), c * 1e-15):
                    late = study.normal(x) @ w + bias
                    self.assertTrue(
                        np.all(
                            (s * late - 0.25) * np.maximum(study.length(x), 1e-12)
                            <= (n * x).sum(-1) + 1e-12
                        )
                    )

    def test_strict_threshold_and_work(self):
        signals = np.zeros((8, 6, 3))
        pick = np.arange(6) < 4
        signals[6, :3, 1] = 0.25
        upper = np.zeros((2, 3, 4))
        upper[0, 0, 0] = upper[1, 1, 0] = -1e-8
        result = study.summarize(upper, signals, pick)
        self.assertEqual(result["directRemaining"], 1)
        self.assertEqual(result["workFloor"], 34)
        self.assertFalse(result["cannotBeat"])
        upper[0, 0, 0] = upper[1, 1, 0] = -1.01e-8
        result = study.summarize(upper, signals, pick)
        self.assertEqual(result["forced"], 1)
        self.assertEqual(result["workFloor"], result["directWork"])
        self.assertTrue(result["cannotBeat"])
        self.assertEqual(result["blockedBySupport"], [0, 0, 0])

    def test_independent_replay_and_tampering(self):
        rng = np.random.default_rng(44)
        h = rng.standard_normal((6, 8))
        w = rng.standard_normal(9)
        w[-1] = -0.01
        z = study.certificate(h, w)
        study.verifyplanes(z, w)
        center = study.suffix.forward(torch.from_numpy(h)).numpy()[:, 0]
        score = study.normal(center) @ w[:-1] + w[-1]
        info = study.verify_samples(h, w, z, 0, score)
        self.assertEqual(info["samples"], 6 * 33)
        z["bounds"][0, 1, 0] += 1e-4
        with self.assertRaises(AssertionError):
            study.verifyplanes(z, w)
