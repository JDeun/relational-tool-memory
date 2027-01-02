"""Profile-independent controls and analytic checks for same-value refresh."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoseparaterefresh_score as s
import rtm_repair_memoseparaterisk_score as fixed
from test_repair_memoseparaterisk_score import _example


class Refresh(unittest.TestCase):
    def test_no_profile_effect(self):
        _, z, prior, x = _example()
        old = fixed.evaluate(z, prior, x)
        a = s.p.policy(x)
        pins = {7948: "readers", 7954: "choices", 7955: "fixed", 7960: s.LOCK}
        with (
            patch.dict(s.PINS, pins),
            patch.object(s.io, "load", side_effect=[z, x, old, a]),
        ):
            meta, y = s.report()
            self.assertEqual(meta["sources"], list(pins.values()))
            s.PINS[7960] = "changed"
            with self.assertRaises(ValueError):
                s.report()
        g = y["groups"]
        for j in (0, 1, 2, 3, 5):
            np.testing.assert_allclose(g[..., j], old["groups"][..., j], atol=1e-12)
        np.testing.assert_allclose(g[..., 4], (g[..., 0] + g[..., 1]) / 2, atol=1e-12)
        np.testing.assert_allclose(y["update"], np.zeros((2, 1)), atol=1e-12)
        np.testing.assert_array_equal(y["againstFixed"], np.ones((2, 1)))
        np.testing.assert_array_equal(y["refreshPass"], False)
        np.testing.assert_array_equal(y["superior"], False)
        self.assertTrue((y["guard"] < -0.01).all())
        np.testing.assert_array_equal(y["keep"], True)
        np.testing.assert_array_equal(y["directPass"], True)
        for key, width in (("adjusted", 4), ("againstDirect", 5)):
            self.assertEqual(y[key].shape, (2, width))
            np.testing.assert_allclose(y[key], 4 * width / 65536)

    def test_profile_changes_even_if_return_repeated(self):
        _, z, prior, x = _example()
        # Only copy the old observation when it has the lower error profile.
        z["vote"][:, :2, ..., 0] = 0
        old = fixed.evaluate(z, prior, x)
        a = s.p.policy(x)
        y = s.evaluate(z, x, old, a)
        e, f = s.RATES.T
        # A call checking the old slot selects profile 2 iff j >= k + 2.
        # Checking the recent slot selects it iff k >= i + 2 and j > k.
        cdf_i = s.law(12, e).cumsum(0)
        cdf_j = s.law(12, f).cumsum(0)
        check = s.law(12, s.ERROR)
        after_old = (1 - cdf_j[1:12]).T @ check[:11]
        after_recent = (cdf_i[:11] * (1 - cdf_j[2:])).T @ check[2:]
        i, j = np.indices((13, 13))
        skipped = np.einsum(
            "ir,jr,ju,ij->ru",
            s.law(12, e),
            s.law(12, f),
            check[::-1].cumsum(0)[::-1],
            j >= i + 2,
        )
        expected = 0.5 + skipped * (0.5 - e[:, None]) + after_old * (0.5 - s.ERROR)
        other = 0.5 + (skipped + after_recent) * (0.5 - e[:, None])
        g = y["groups"][0, 0, :, :, 0]
        np.testing.assert_allclose(g[..., 0], expected, atol=1e-12)
        np.testing.assert_allclose(g[..., 1], other, atol=1e-12)
        np.testing.assert_allclose(g[..., 4], (expected + other) / 2, atol=1e-12)
        np.testing.assert_allclose(
            y["update"], expected.mean() - old["summary"][0, 0, 0], atol=1e-12
        )
        np.testing.assert_allclose(y["againstFixed"], 4 / 65536)
        a["after"][0, 0, 1] = 2
        with self.assertRaises(AssertionError):
            s.evaluate(z, x, old, a)
