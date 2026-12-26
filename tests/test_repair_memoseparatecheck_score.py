"""Synthetic checks for one intervention under a precommitted audit policy."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memoseparatecheck_score as s


def _example():
    # The internal reader copies the earlier value. All other readers abstain.
    v = np.zeros((2, 3, 64, 2, 2, 2, 17), dtype=np.int8)
    v[..., 0] = 1 - 2 * np.arange(2)[:, None]
    r = np.zeros((64, 3, 3), dtype=int)
    r[:, :, 2] = 1
    c = np.zeros((2, 169, 64, 2, 2, 2, 5), dtype=np.int8)
    c[..., 0] = 2
    c[..., 1] = 1
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    c[..., 2] = (1 + np.sign(i - j))[:, None, None, None, None]
    return (
        {"runs": r},
        {"vote": v, "rates": s.RATES.copy(), "mix": s.mix()},
        {"choice": c, "rates": s.RATES.copy(), "profile": profile},
    )


class Checks(unittest.TestCase):
    def test_each_intervention(self):
        d, z, x = _example()
        y = s.evaluate(d, z, x)
        self.assertEqual(y["groups"].shape, (2, 16, 5, 17, 6))
        self.assertEqual(y["summary"].shape, (2, 17, 6))
        self.assertEqual(y["vsNone"].shape, (2, 17, 5))
        e = s.RATES[:, 0]
        g = y["groups"][0, 0, :, 0]
        np.testing.assert_allclose(g[:, 0], 1)
        np.testing.assert_allclose(g[:, 1], 1 - 0.5 * e)
        np.testing.assert_allclose(g[:, 3], 1 - e)
        np.testing.assert_allclose(g[:, 4], 1 - e)
        np.testing.assert_allclose(g[:, 5], 1 - e)
        np.testing.assert_allclose(y["vsNone"][:, 0, 0], e.mean())
        np.testing.assert_allclose(y["groups"][..., 1:, :], 0.5)
        for key, k in (("adjusted", 4), ("againstDirect", 5)):
            self.assertEqual(y[key].shape, (2, k))
            np.testing.assert_allclose(y[key], 2 * k * 2 / 65536)
        np.testing.assert_array_equal(y["superior"], True)

    def test_prior_profile_and_original_observations(self):
        d, z, x = _example()
        # Only profile 2 checks the earlier slot, and only if its
        # original observation was 1. Violated by consulting corrected labels.
        for k in range(169):
            x["choice"][:, k, ..., 0] = 0
            if x["profile"][k] == 2:
                x["choice"][:, k, :, :, 1, :, 0] = 2
        z["vote"][:, :2, ..., 0] = 0
        e = s.RATES[:, 0]
        p = s.mix()[:, 2]
        g = s.outcomes(d, z, x)
        np.testing.assert_allclose(
            g[1, 8, :, 0, 0], 0.5 * (1 - p) + p * (1 - e / 2), atol=1e-12
        )
        np.testing.assert_allclose(
            g[1, 8, :, 0, 5], 0.5 * (1 - p) + p * (1 - e), atol=1e-12
        )

    def test_collisions_and_no_change(self):
        d, z, x = _example()
        d["runs"].fill(0)
        with self.assertRaises(AssertionError):
            s.evaluate(d, z, x)
        z["vote"].fill(0)
        z["vote"][:, 2, ..., 0] = 1
        y = s.evaluate(d, z, x)
        np.testing.assert_allclose(y["vsNone"], 0, atol=1e-12)
        np.testing.assert_array_equal(y["keep"], False)
        for side in range(2):
            for h, b in ((0, 1), (1, 0)):
                x["choice"][0, 0, 0, side, h, b, 0] = 0
                with self.assertRaises(AssertionError):
                    s.outcomes(d, z, x)
                x["choice"][0, 0, 0, side, h, b, 0] = 2

    def test_comparator_order(self):
        d, z, x = _example()
        z["vote"][..., 8] = 1 - 2 * np.arange(2)
        y = s.evaluate(d, z, x)
        np.testing.assert_allclose(y["lead"][:, :3], 0.5)
        np.testing.assert_allclose(y["lead"][:, 3], s.RATES[:, 1].mean())
        np.testing.assert_allclose(y["lead"][:, 4], 0, atol=1e-12)
        np.testing.assert_array_equal(y["keep"], True)
        np.testing.assert_array_equal(y["directPass"], False)

    def test_bad_tickets_or_profiles(self):
        d, z, x = _example()
        x["choice"].flat[0] = -1
        with self.assertRaises(ValueError):
            s.evaluate(d, z, x)
        x["choice"].flat[0] = 2
        x["profile"][0] = 2
        with self.assertRaises(AssertionError):
            s.evaluate(d, z, x)

    def test_fresh_returns_and_freeze(self):
        d, z, x = _example()
        values = {
            s.src.DEST: d,
            s.src.file(7948, "policy"): z,
            s.p.file(7951, "policy"): x,
        }
        pins = {7945: "data", 7948: "vote", 7951: s.LOCK}
        fresh = d["runs"][:, :2, 1:].copy()
        with (
            patch.dict(s.PINS, pins),
            patch.object(s.io, "load", side_effect=lambda path, pin: values[path]),
            patch.object(s.p, "reexecute", return_value=fresh) as rerun,
        ):
            meta, y = s.report()
            rerun.assert_called_once_with(d)
            self.assertEqual(meta["sources"], list(pins.values()))
            np.testing.assert_array_equal(y["returns"], fresh)
            fresh[0, 0, 0] = 99
            with self.assertRaises(AssertionError):
                s.report()
            s.PINS[7951] = "changed"
            with self.assertRaisesRegex(ValueError, "Changed check allocation"):
                s.report()
