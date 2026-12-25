"""Unregistered, generated state and margin comparisons."""

import json
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_prefill_study as study


@unittest.skipIf(torch is None, "requires torch")
class TestRead(unittest.TestCase):
    def test_trace_and_shift(self):
        raw = {k: v[None] for k, v in study.collect(4318).items()}
        raw["endpoints"][:, 3] = raw["endpoints"][:, 2]
        raw["final"][:, 3] = raw["final"][:, 2]
        analysis = study.analyze(raw)
        self.assertTrue(analysis["commonOptimizationPass"])
        json.dumps(analysis, allow_nan=False)
        raw["final"][0, 3, 4] += 1.0
        self.assertFalse(study.analyze(raw)["commonOptimizationPass"])

    def test_projected_route_boundaries(self):
        h = np.zeros((6, 8, 8), np.float64)
        h[:, :, 0] = 1.0
        h[:, 1::2, 0] = 0.0
        h[:, 1::2, 1] = 1.0
        r, theta, v = np.zeros(18), np.zeros(9), np.zeros(8)
        theta[0] = 0.5
        v[2] = 1
        for g in (0.0, -0.25, 0.25, 0.249):
            r[-1] = g
            row = study.route42(h, r, theta, v)
            study.validate_route(h, (r, theta, v), row)
            self.assertTrue(row["strong"][:, ::2].all())
            self.assertTrue((row["sent"][:, 1::2] == (abs(g) >= 0.25)).all())
            if abs(g) >= 0.25:
                self.assertTrue((row["bits"][:, 1::2] == (g < 0)).all())
        v[2] = 0.1
        with self.assertRaises(ValueError):
            study.route42(h, r, theta, v)
