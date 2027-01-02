import unittest

import numpy as np
import rtm_repair_iodelta_policy as p


class Readers(unittest.TestCase):
    def test_split(self):
        a = p.feature("A\nB\nRequest: `x12` to `x112`.\nQ\nA")
        z = np.array([3, 4, 3, 2, 2, 2, 3])
        np.testing.assert_allclose(a, z / np.linalg.norm(z))

    def test_excluded_group(self):
        gen = np.random.default_rng(7069)
        raw = {
            "calibrationLogits": gen.normal(size=(2, 64, 2, 2)),
            "calibrationScore": gen.normal(size=(2, 64, 3)),
        }
        idx = np.array(list(np.ndindex(8, 2, 2, 2)))
        h = gen.normal(size=64)
        beta = p.train(raw, idx, h)
        idx[idx[:, 0] == 5, 2] ^= 1
        after = p.train(raw, idx, h)
        np.testing.assert_array_equal(after[5], beta[5])
        self.assertFalse(np.array_equal(after[4], beta[4]))

    def test_zero_distance(self):
        data = p.io.load(p.src.DEST, p.PINS[7066])
        data["history"][:] = data["history"][0]
        vals = p.visible(data, data["prompt"], data["index"][:, :2])
        np.testing.assert_array_equal(vals, np.zeros(64))

    def test_real_display_swap(self):
        d = p.io.load(p.src.DEST, p.PINS[7066])
        a = p.visible(d, d["prompt"], d["index"][:, :2])
        d["receipt"] *= -1
        b = p.visible(d, d["prompt"][:, ::-1], d["index"][:, :2])
        np.testing.assert_allclose(a, -b)
        self.assertTrue((abs(a) > 0).any())
