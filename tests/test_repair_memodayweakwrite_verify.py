"""Synthetic controls for omission of the uncertain-direction vector."""

import unittest

import numpy as np
import rtm_repair_memodayweakwrite_verify as audit


def surfaces():
    compact = np.random.default_rng(4).normal(size=(8, 9, 16, 16)).astype(np.float32)
    compact[:4, 4] = compact[0, 4]
    for full in audit.FULL:
        compact[full + 1, [0, 8]] = compact[full, [0, 8]]
    original = np.zeros((10, 9, 16, 16), np.float32)
    original[[0, 3, 4]] = compact[[0, 4, 6]]
    reference = compact[[1, 2, 3, 5, 7]].astype(float)
    sealed = np.concatenate((compact, original[8:]))
    return compact, original, reference, sealed


class WeakAudit(unittest.TestCase):
    def test_sign_and_provenance(self):
        c, o, r, s = surfaces()
        self.assertTrue(audit.surfaces(c, o, r, s)[2])
        c[6, 3, 0, 0] = 1e-8
        o[4, 3, 0, 0] = s[6, 3, 0, 0] = 0
        err, flips, valid = audit.surfaces(c, o, r, s)
        self.assertLess(err.max(), 1e-4)
        self.assertEqual(flips[6], 1)
        self.assertFalse(valid)
        s[8, 3, 0, 0] = 2
        with self.assertRaises(AssertionError):
            audit.surfaces(c, o, r, s)

    def test_endpoints_and_neutral(self):
        for j, tick in ((1, 0), (3, 4), (5, 8), (7, 0)):
            c, o, r, s = surfaces()
            c[j, tick, 0, 0] = s[j, tick, 0, 0] = 20
            r[[1, 2, 3, 5, 7].index(j), tick, 0, 0] = 20
            self.assertFalse(audit.surfaces(c, o, r, s)[2])

    def test_direct_uses_separate_x_and_z_heads(self):
        x = np.ones((2, 64, 4, 1), np.float32)
        x[0] = 3
        raw = {"x": x, "z": 3 * x}
        head = {}
        for name, w in (("avgX", 1), ("avgZ", -2)):
            head[name + "_loc"] = np.zeros((2, 1))
            head[name + "_sd"] = np.full((2, 1), 2.0)
            head[name + "_w"] = np.full((2, 1), w)
            head[name + "_bias"] = np.zeros(2)
        t = {
            "A": np.ones((3, 1, 1)),
            "B": np.zeros((3, 1, 1)),
            "V": np.arange(3).reshape(3, 1, 1),
        }
        px, pz = audit.without_u(raw, t, head)
        np.testing.assert_allclose(px[4], 1)
        np.testing.assert_allclose(px[8], 1.5 + np.tanh(0.5))
        np.testing.assert_allclose(pz[0], -3 + 4 * np.tanh(0.5))

    def test_paired_intervals(self):
        s = {
            "context": np.zeros((2, 3, 2, 10, 512, 16)),
            "ci": np.zeros((2, 3, 2, 10, 2)),
            "restored": True,
        }
        s["context"][:, 0, 0, 0] = 1 / 16
        s["context"][:, 0, 0, 4] = 2 / 16
        s["context"][:, 0, 0, 6] = 0.5 / 16
        s["context"][:, 0, 1, 5] = 2 / 16
        s["mean"] = s["context"].sum(-1).mean(-1)
        s["ci"][:, 0, 0, 1] = 1
        s["diff"] = np.array([[1, 2, 0.5]] * 2)
        s["shared"] = np.array([[0, -2, 0]] * 2)
        s["bounds"] = np.repeat(s["diff"][..., None], 2, axis=-1)
        s["useful"] = np.array([[True, False, False]] * 2)
        audit.check_pairs(s)
        s["bounds"][1, 1, 0] = 1.999
        with self.assertRaises(AssertionError):
            audit.check_pairs(s)
