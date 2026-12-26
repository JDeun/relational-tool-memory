"""Independent checks of arithmetic controls and the registered comparison families."""

import unittest

import numpy as np
from test_repair_memoeditmap_results import get, validate
from test_repair_memofield_results import confirm


def same(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)


class ArithmeticResults(unittest.TestCase):
    def test_paths(self):
        y = get(7826)
        g = y["groups"][:, :, [0, 2]]
        validate(g[..., 0] - g[..., 6], y["adjusted"])
        a = g[..., :1] - g[..., [1, 2, 3, 4, 5, 7, 8]]
        validate(a.reshape(2, 16, 14), y["againstDirect"])
        validate(g[:, :, 1, :1] - g[:, :, 0, :1], y["probeAdjusted"])
        z = get(7825)
        for j in range(2):
            d = get(7823 + j)
            self.assertEqual(d["params"][0], d["params"][1])
            self.assertEqual(d["params"][2], 160)
            self.assertEqual(d["control"][:, 0].max(), 0)
            # Use the live full model, with no reference to the measured replay.
            full = d["live"].astype(float)
            result = (full[..., 0, 0] + full[..., 1, 1]) - (
                full[..., 1, 0] + full[..., 0, 1]
            )
            np.testing.assert_array_equal(np.sign(result), z["vote"][j, ..., 0])
            clean = d["restored"].reshape(64, 2, 2, 2).astype(float)
            margin = np.diff(np.diff(clean, axis=3), axis=2).reshape(64, 2)
            np.testing.assert_array_equal(np.sign(margin), z["vote"][j, :, :, 2, 0])

    def test_no_leakage(self):
        import rtm_repair_memocalcvalue_policy as p

        d = get(7822)
        z = get(7825)
        original = get(7831)
        # The value computation must not consult a probe answer or joint score.
        d["runs"][:, 1, 1:] = "?"
        d["support"][:, :, 1:] = 0
        z["margins"][:, :, :, 1:] = np.nan
        z["vote"][:, :, :, 1:] = 0
        result = p.policy(d, z)
        for key in ("value", "order", "uncertain", "counts"):
            np.testing.assert_array_equal(original[key], result[key])

    def test_execution(self):
        g = get(7826)["groups"]
        y = get(7832)
        a = y["groups"]
        same(a[:, :, :9, 5, 0], g[:, :, 0])
        same(a[:, :, :9, 6, 0], g[:, :, 2])
        validate(a[:, :, 0, 0] - a[:, :, 0, 1], y["adjusted"])
        validate(a[:, :, 0, :1, 0] - a[:, :, 0, 2:4, 0], y["alternativeAdjusted"])
        validate(
            a[:, :, :1, 0, 0] - a[:, :, [1, 2, 3, 7, 8, 9], 0, 0], y["againstDirect"]
        )

    def test_reliability(self):
        g = get(7826)["groups"]
        y = get(7829)
        x = y["groups"]
        same(x[:, :, 0, 2, :, 1], g[:, :, 2])
        same(x[:, :, 0, 2, :, 3], g[:, :, 1])
        same(x[:, :, 0, 2, :, 2], g[:, :, 0])
        same(x[:, :, 2, :, :, 2], 0.5)
        m = x.mean((2, 3))
        confirm(m[:, :, 0, :1] - m[:, :, 0, [1, 3]], y["adjusted"])
        confirm(m[:, :, 0, :1] - m[:, :, 0, 4:5], y["commonAdjusted"])
        confirm(m[:, :, :1, 0] - m[:, :, [1, 2, 3, 7, 8], 0], y["againstDirect"])

    def test_audit(self):
        y = get(7835)
        x = y["groups"].mean((3, 4))
        a = x.mean(0)
        confirm(x[1, :, :, 0, :1] - x[1, :, :, 0, 1:2], y["adjusted"])
        confirm(a[:, :, 0, :1] - a[:, :, 0, 4:5], y["againstSingle"])
        confirm(a[:, :, :1, 0] - a[:, :, [1, 2, 3, 7, 8], 0], y["againstDirect"])

    def test_pooling(self):
        y = get(7838)
        k = get(7829)["groups"]
        a = get(7835)["groups"]
        for i, j in [(1, 4), (2, 0), (3, 1), (4, 3), (5, 2)]:
            same(y["known"][..., i], k[..., j])
        for i, j in [(1, 10), (2, 0), (3, 8), (4, 9)]:
            same(y["unknown"][..., i], a[..., j])
        m = y["groups"]
        confirm(m[:, :, 0, :1] - m[:, :, 0, 1:3], y["adjusted"])
        confirm(m[:, :, :1, 0] - m[:, :, [1, 2, 3, 7, 8], 0], y["againstDirect"])
