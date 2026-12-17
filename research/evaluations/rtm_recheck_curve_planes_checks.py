"""R1065–66. Verify exact cubic projection, design cardinalities, and real replay masks."""

import unittest

import numpy as np
import rtm_recheck_curve_cost as cost


class PlaneChecks(unittest.TestCase):
    def test_lower_effects_unchanged(self):
        steps = np.arange(8) * 8 + 1
        seen = (steps[:, None] <= np.arange(64)).astype(int)
        bits = ((np.arange(256)[:, None] >> np.arange(8)) & 1)[:, :, None] * seen
        p = 0.1 + bits.sum(1) * 0.01 + bits[:, [0, 1, 3]].prod(1) * 0.1
        blocks = cost.planes.design()
        _, doc = cost.planes.verify(p[None], steps[None], blocks)
        self.assertLess(doc["maxInputChange"], 1e-12)
        idx = np.flatnonzero(blocks[0] & (1 << np.arange(8)))
        p += 0.1 * bits[:, idx].prod(1)
        _, doc = cost.planes.verify(p[None], steps[None], blocks)
        self.assertAlmostEqual(doc["maxInputChange"], 0.1 * (1 / 14 - 1 / 70))
        self.assertLess(doc["maxIdentityError"], 1e-12)

    def test_balanced_run_agrees_on_endpoints(self):
        masks = cost.plans()
        self.assertEqual(len(masks["balanced"]), 72)
        self.assertTrue(set(masks["balanced"]) < set(masks["exact"]))
        self.assertEqual(set(masks["single"]), {255})
        self.assertTrue({0, 255}.issubset(masks["balanced"]))
