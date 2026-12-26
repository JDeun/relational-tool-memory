"""Synthetic direction and relation alternatives."""

import unittest

import numpy as np
from rtm_repair_memodaydory_relay_check import verify
from rtm_repair_memodaydory_relay_exit import check_work, masks, replay, summarize


class Transfer(unittest.TestCase):
    def setUp(self):
        self.z = np.array([0.25, -0.5, 0.24999, -0.6])
        self.o = np.array([[0.25, -0.1], [-0.5, 0.1], [0.5, 0.2], [-0.2, -0.05]])
        self.w = np.arange(1, 9).reshape(1, 8)
        self.full = np.ones((2, 4, 2), np.float32)
        self.full[1] *= -1
        self.raw = replay(self.z, self.o, self.full, self.w)

    def test_policy(self):
        e = self.raw["exitmask"]
        p = self.raw["pred"]
        self.assertTrue(verify(self.z, self.o, self.full, e, p))
        self.assertEqual(e.sum((1, 2)).tolist(), [3, 5, 5, 6, 6, 7])
        self.assertEqual(
            p[0, 1].tolist(),
            [[True, False], [False, False], [True, True], [True, True]],
        )
        other = replay(self.z, self.o[:, ::-1], self.full[:, :, ::-1], self.w[:, ::-1])
        np.testing.assert_equal(p, other["pred"][:, :, :, ::-1])
        np.testing.assert_equal(e, other["exitmask"][:, :, ::-1])
        q = replay(-self.z, self.o, self.full, self.w)
        np.testing.assert_equal(p[:, 2], q["pred"][:, 1])

    def test_risk(self):
        ref = np.zeros((4, 6), np.int64)
        ref[:, 3] = np.arange(4)
        yes = np.array([[True, False], [True, True], [False, True], [True, True]])
        s = summarize(self.raw, ref, yes, self.z, self.o)
        self.assertEqual(s["errorTable"], [[1, 1], [0, 0]])
        self.assertEqual(s["weakBothWrong"], 1)
        self.assertEqual(s["weakWrongBits"], 2)
        self.assertFalse(s["noLoss"])
        yes[1] = False
        self.assertTrue(summarize(self.raw, ref, yes, self.z, self.o)["noLoss"])

    def test_batch_budget(self):
        e, k, t = map(self.raw.get, ("exitmask", "kept", "paddedTokenLayers"))
        self.assertTrue(check_work(e, k, t, self.w))
        t[0, 0] += 1
        with self.assertRaises(ValueError):
            check_work(e, k, t, self.w)

    def test_randomized(self):
        g = np.random.default_rng(126)
        for size in (4, 16, 96):
            z = g.normal(size=size)
            o = g.normal(size=(size, 2))
            f = g.normal(size=(2, size, 2)).astype(np.float32)
            w = g.integers(7, 100, (size // 4, 8))
            raw = replay(z, o, f, w)
            self.assertTrue(verify(z, o, f, raw["exitmask"], raw["pred"]))
            self.assertTrue(
                check_work(raw["exitmask"], raw["kept"], raw["paddedTokenLayers"], w)
            )
        with self.assertRaises(ValueError):
            masks(z, np.full_like(o, np.nan))
