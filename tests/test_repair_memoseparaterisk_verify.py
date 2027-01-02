"""Synthetic comparisons with a noisy source and shared call budget."""

import unittest
from functools import lru_cache
from math import comb

import numpy as np
import rtm_repair_memoseparaterisk_policy as p
import rtm_repair_memoseparaterisk_score as score
import rtm_repair_memoseparaterisk_verify as v
import test_repair_memoseparatecheck_verify as fixture


@lru_cache(maxsize=1)
def _example():
    d, z, prior, clean = fixture._example()
    x = p.policy(d, z, prior)
    groups, calls = score.outcomes(z, prior, x)
    y = {"groups": groups, "calls": calls, "summary": groups.mean((1, 2, 3))}
    return d, z, prior, x, y, clean


class Risk(unittest.TestCase):
    def test_transport_and_endpoints(self):
        d, z, prior, x, y, clean = _example()
        g = v.verify(d, z, prior, x, y)["groups"]
        self.assertEqual(g.shape, (2, 16, 5, 4, 17, 6))
        np.testing.assert_allclose(
            g[:, :, :, 0, :, 4], clean["groups"][..., 0], atol=1e-12, rtol=0
        )
        for k in range(4):
            np.testing.assert_allclose(
                g[:, :, :, k, :, 5], clean["groups"][..., 5], atol=1e-12, rtol=0
            )
            # The unconditional rule ignores third-source audits. Its
            # utility is affine in the replacement error probability.
            t = x["error"][k] / x["error"][-1]
            np.testing.assert_allclose(
                g[:, :, :, k, :, 4],
                (1 - t) * g[:, :, :, 0, :, 4] + t * g[:, :, :, -1, :, 4],
                atol=1e-12,
                rtol=0,
            )

    def test_calls_by_complement(self):
        *_, x, y, _clean = _example()

        def law(rate):
            return np.array(
                [comb(12, k) * rate**k * (1 - rate) ** (12 - k) for k in range(13)]
            )

        for i, (e, f) in enumerate(x["rates"]):
            skip = np.cumsum(law(e)) * np.cumsum(law(f))
            for j, q in enumerate(x["error"]):
                self.assertAlmostEqual(y["calls"][i, j], 1 - law(q) @ skip, places=12)

    def test_eligibility_overrides_zero_effect(self):
        d, z, _, _, _, _ = _example()
        margins = z["margins"].copy()
        margins[..., 14:16] = margins[..., :1]
        z = {
            **z,
            "margins": margins,
            "vote": np.where(abs(margins) > 1e-12, np.sign(margins), 0).astype(np.int8),
        }
        prior = p.parent.policy(d, z)
        choices = v._allocations(d, z, prior)["choice"]
        # i=2, j=1. At k=0 both are eligible. At k=1 only old is.
        np.testing.assert_array_equal(choices[:, 27, 0, ..., 0], 1)
        np.testing.assert_array_equal(choices[:, 27, 1, ..., 0], 2)
        np.testing.assert_array_equal(choices[:, 27, 1, ..., 2], 1)
        np.testing.assert_array_equal(choices[:, 15, 1, ..., 0], 0)
        np.testing.assert_array_equal(choices[:, 27, 2], 1)

    def test_corruption(self):
        d, z, prior, x, y, _ = _example()
        choice = x["choice"].copy()
        choice[0, 1, 1, 0, 0, 0, 0, 1] = 0
        with self.assertRaisesRegex(AssertionError, "choice"):
            v.verify(d, z, prior, {**x, "choice": choice}, y)
        with self.assertRaisesRegex(AssertionError, "calls"):
            v.verify(d, z, prior, x, {**y, "calls": y["calls"] + 0.00001})
        with self.assertRaisesRegex(AssertionError, "groups"):
            v.verify(d, z, prior, x, {**y, "groups": y["groups"][:, :, :, ::-1]})
