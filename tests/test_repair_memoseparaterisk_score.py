"""Noiseless replay, bad rechecks, and exact conditional budgets."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoseparaterisk_score as s
from test_repair_memoseparatecheck_score import _example as _clean


def _example():
    d, z, prior = _clean()
    i, j = np.indices((13, 13)).reshape(2, -1)
    use = np.maximum(i, j)[:, None] > np.arange(13)
    choice = np.ones((2, 169, 13, 64, 2, 2, 2, 4), dtype=np.int8)
    choice[:, use] = [2, 0, 0, 0]
    x = {
        "choice": choice,
        "use": use,
        "profile": prior["profile"].copy(),
        "rates": s.RATES,
        "error": s.ERROR,
    }
    return d, z, prior, x


class Risk(unittest.TestCase):
    def test_calls_and_errors(self):
        d, z, prior, x = _example()
        y = s.evaluate(z, prior, x)
        self.assertEqual(y["groups"].shape, (2, 16, 5, 4, 17, 6))
        self.assertEqual(y["summary"].shape, (2, 17, 6))
        self.assertEqual(y["byError"].shape, (2, 4, 17, 6))
        self.assertEqual(y["vsNone"].shape, (2, 17, 5))
        e, f = s.RATES.T
        # Skip if both original audit counts are at most k.
        a = s.law(12, e).cumsum(0)
        b = s.law(12, f).cumsum(0)
        calls = 1 - (a * b).T @ s.law(12, s.ERROR)
        np.testing.assert_allclose(y["calls"], calls, atol=1e-12)
        g = y["groups"][0, 0, :, :, 0, :]
        expected = (1 - calls) * (1 - e[:, None]) + calls * (1 - s.ERROR)
        np.testing.assert_allclose(g[..., 0], expected, atol=1e-12)
        np.testing.assert_allclose(
            g[..., 4], np.broadcast_to(1 - s.ERROR, (5, 4)), atol=1e-12
        )
        for j in (1, 2, 3, 5):
            np.testing.assert_allclose(
                g[..., j], np.broadcast_to(1 - e[:, None], (5, 4)), atol=1e-12
            )
        np.testing.assert_allclose(y["guard"], (expected[:, -1] + e - 1).mean())
        self.assertTrue((y["guard"] < -0.01).all())
        np.testing.assert_array_equal(y["keep"], False)
        np.testing.assert_array_equal(y["directPass"], True)
        np.testing.assert_array_equal(y["superior"], False)
        for k, n in (("adjusted", 3), ("againstDirect", 5)):
            np.testing.assert_allclose(y[k], 2 * n * 2 / 65536)
        old = s.check.evaluate(d, z, prior)
        np.testing.assert_allclose(
            y["groups"][:, :, :, 0, :, 4], old["groups"][..., 0], atol=1e-12
        )
        for r in range(4):
            np.testing.assert_allclose(
                y["groups"][:, :, :, r, :, 5], old["groups"][..., 5], atol=1e-12
            )

    def test_sign_and_order(self):
        _, z, prior, x = _example()
        z["vote"][..., 8] = 1 - 2 * np.arange(2)
        y = s.evaluate(z, prior, x)
        expected = y["summary"][:, 0, 0]
        np.testing.assert_allclose(
            y["lead"][:, 3], expected - y["summary"][:, 8, 0], atol=1e-12
        )
        np.testing.assert_allclose(
            y["lead"][:, 4], expected - y["summary"][:, 8, 3], atol=1e-12
        )
        self.assertFalse(np.allclose(y["lead"][:, 3], y["lead"][:, 4]))

    def test_mutations(self):
        _, z, prior, x = _example()
        x["use"][0, 0] = True
        with self.assertRaises(AssertionError):
            s.evaluate(z, prior, x)
        x["use"][0, 0] = False
        x["choice"].flat[0] = 0
        with self.assertRaises(AssertionError):
            s.evaluate(z, prior, x)
        x["choice"].flat[0] = -1
        with self.assertRaises(ValueError):
            s.evaluate(z, prior, x)

    def test_report_checks_prior(self):
        d, z, prior, x = _example()
        saved = s.check.evaluate(d, z, prior)
        saved["returns"] = d["runs"][:, :2, 1:].copy()
        pins = {7945: "data", 7948: "vote", 7951: "prior", 7952: "old", 7954: s.LOCK}
        values = dict(zip(pins.values(), [d, z, prior, saved, x], strict=True))
        with (
            patch.dict(s.PINS, pins),
            patch.object(s.io, "load", side_effect=lambda path, pin: values[pin]),
        ):
            meta, y = s.report()
            self.assertEqual(meta["sources"], list(pins.values()))
            np.testing.assert_array_equal(y["returns"], saved["returns"])
            saved["returns"].flat[0] = 3
            with self.assertRaises(AssertionError):
                s.report()
            saved["returns"].flat[0] = 0
            saved["groups"].flat[0] += 0.005
            with self.assertRaises(AssertionError):
                s.report()
            s.PINS[7954] = "modified"
            with self.assertRaisesRegex(ValueError, "Changed check"):
                s.report()
