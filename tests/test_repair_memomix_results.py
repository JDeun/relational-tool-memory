"""Independent archived comparisons for the noisy recheck study R7990–7992."""

import unittest

import numpy as np
from test_repair_memofield_results import confirm, get


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


class MixResults(unittest.TestCase):
    def test_replication_and_prior_panels(self):
        score = get(7991)
        g = score["groups"]
        self.assertEqual(g.shape, (2, 2, 16, 4, 17, 5))
        np.testing.assert_array_equal(get(7990)["error"], [0, 0.10, 0.25, 0.45])
        self.assertTrue(((g >= 0) & (g <= 1)).all())
        same(g.mean((2, 3)), score["summary"])
        verified = get(7992)
        for name in ("groups", "summary"):
            same(verified[name], score[name])

        # Match all shared fixed readers, including four individual ablations.
        # Retaining ignores the noisy return. Replacing at zero error matches
        # the prior experiment's exact random recheck in every field.
        fixed = (0, 1, 2, 5, 6, 7, 8, 11, 12, 14, 15)
        prior = (1, 7, 8, 9, 10, 11, 12, 16, 17, 2, 3)
        for panel, run in enumerate((7979, 7985)):
            old = get(run)["groups"].mean(2)
            for reader, column in zip(fixed, prior, strict=True):
                same(g[panel, :, :, 0, reader, 3], old[:, :, 1, column])
                for q in range(4):
                    same(g[panel, :, :, q, reader, 4], old[:, :, 0, column])

    def test_paired_families_and_safety(self):
        y = get(7991)
        g = y["groups"]
        mix = g[..., 0, 0]

        def family(pairs, count, change, adjusted):
            # Subtract before marginalizing over recheck errors within field.
            # The independent test helper enumerates two halves of eight
            # fields and computes Holm over the entire family including ties.
            delta = np.stack(
                [(mix - g[..., reader, rule]).mean(-1) for reader, rule in pairs], -1
            )
            self.assertEqual(delta.shape, (2, 2, 16, count // 4))
            self.assertEqual(y[adjusted].shape, (2, 2, count // 4))
            same(delta.mean(2), y[change])
            confirm(delta.reshape(4, 16, -1), y[adjusted])
            return delta.mean(2), y[adjusted]

        gain, p = family([(0, k) for k in range(1, 5)], 16, "gains", "adjusted")
        controls = [(r, k) for r in (1, 2, 5, 6, 7, 8) for k in range(5)]
        lead, q = family(controls, 120, "lead", "againstDirect")
        family([(16, 0)], 4, "joint", "againstJoint")

        guard = mix[..., -1].mean(-1) - g[:, :, :, -1, 0, 4].mean(-1)
        same(guard, y["guard"])
        safe = guard >= -0.01
        rule = safe & (gain.min(-1) >= 0.005) & (p.max(-1) <= 0.05)
        internal = rule & (lead.min(-1) >= 0.02) & (q.max(-1) <= 0.05)
        np.testing.assert_array_equal(y["rule"], rule)
        np.testing.assert_array_equal(y["internal"], internal)
