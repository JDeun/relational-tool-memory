import unittest

import numpy as np
from rtm_repair_memomix_score import audits, comparisons, events


class MixScores(unittest.TestCase):
    def test_audit_laws(self):
        for s in range(2):
            a = audits(s)
            np.testing.assert_array_equal(a[:, :, 0, :, 1:], 0)
            np.testing.assert_allclose(a.sum((0, 3, 4)), 1, atol=1e-12, rtol=0)
            self.assertAlmostEqual((a[:, 0, 3].sum((0, 1)) * np.arange(13)).sum(), 5.4)

    def test_accuracy_of_fresh_source(self):
        for s in range(2):
            mass = events(s)
            prob = sum(
                mass[:, :, h, b, q, t]
                for h, b, q, t in np.ndindex(2, 2, 2, 2)
                if (h, b)[s] ^ q != t
            )
            np.testing.assert_allclose(
                prob, np.tile([0, 0.1, 0.25, 0.45], (5, 1)), rtol=0, atol=1e-12
            )

    def test_comparison_families(self):
        g = np.full((2, 2, 16, 4, 17, 5), 0.5)
        y = comparisons(g)
        for key in ("adjusted", "againstDirect", "againstJoint"):
            np.testing.assert_array_equal(y[key], 1)
        g[..., 0, 0] = 0.7
        z = comparisons(g)
        self.assertTrue(z["internal"].all())
        g[1, 1, :, 3, 0, 0] = 0.47
        self.assertFalse(comparisons(g)["rule"][1, 1])
