"""Synthetic per-tool accuracy and uneven survivor masks."""

import unittest

import numpy as np
import rtm_repair_memowitnessoverlap_verify as p
from rtm_repair_memowitnessbudget_verify import _scores as by_field
from test_repair_memowitnessbudget_verify import fixture


def masks():
    t = np.arange(64)
    return {"keep": np.stack((t >= 0, t <= 4, t == 4))}


class Overlap(unittest.TestCase):
    def test_survivors_have_equal_weight(self):
        x, a = fixture()
        # Only tool four has informative votes and only its second order is
        # informative. The other four survivors share one different field.
        v = x["endpoints"]
        v[:, :, :4] = v[:, :, 5:] = 0
        v[:, :, 4, 0] = 0
        v[1] *= -1
        z = p._scores(x, a, masks())
        expected = np.full((2, 64), 0.5)
        expected[:, 4] = (0.645, 0.355)
        np.testing.assert_allclose(z["tools"][:, :, 0, 0], expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            z["tools"][:, 4, 0, 1], [0.65, 0.35], rtol=0, atol=1e-12
        )
        rates = np.array([0.145, -0.145])[:, None] / np.array([64, 5, 1])
        np.testing.assert_allclose(
            z["summary"][:, :, 0, 0], 0.5 + rates, rtol=0, atol=1e-12
        )
        p.verify(x, a, masks(), z)
        z["tools"][0, 0, 0, 0] += 0.01
        with self.assertRaises(AssertionError):
            p.verify(x, a, masks(), z)

    def test_r8016_recovery_and_permutation(self):
        x, a = fixture()
        rng = np.random.default_rng(8022)
        for k in ("witness", "endpoints"):
            x[k][:] = rng.integers(-1, 2, x[k].shape)
        x["action"][:] = rng.integers(0, 2, x["action"].shape)
        v = x["endpoints"]
        v[..., 1, 0, :] = v[..., 0, 0, :]
        ref = by_field(x, a)
        m = masks()
        z = p._scores(x, a, m)
        grouped = z["tools"].reshape(2, 16, 4, 8, 6).mean(2)
        np.testing.assert_allclose(grouped, ref["groups"].mean(2), atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            z["summary"][:, 0], ref["summary"], atol=1e-12, rtol=0
        )
        order = rng.permutation(64)
        x["endpoints"] = v[:, :, order]
        x["witness"] = x["witness"][order]
        m["keep"] = m["keep"][:, order]
        z["tools"] = z["tools"][:, order]
        p.verify(x, a, m, z)

    def test_invalid_mask(self):
        x, a = fixture()
        keep = masks()["keep"]
        for bad in (keep[1:], keep.astype(int), ~keep):
            with self.assertRaises(ValueError):
                p._scores(x, a, {"keep": bad})
        keep[1] = False
        with self.assertRaises(ValueError):
            p._scores(x, a, {"keep": keep})
