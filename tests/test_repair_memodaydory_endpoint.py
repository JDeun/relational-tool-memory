"""Synthetic controls for endpoint-wise exits."""

import unittest

import numpy as np
from rtm_repair_memodaydory_endpoint import metrics, simulate, verify
from rtm_repair_memodaydory_witness import policies


class DirectExit(unittest.TestCase):
    def setUp(self):
        self.z = np.array([0.25, -0.5, 0.1, -0.6])
        self.o = np.array([[0.25, -0.25], [-0.5, 0.1], [0.5, 0.5], [-0.2, -0.05]])
        self.w = np.arange(1, 9).reshape(1, 8)
        self.p = np.array([[2, 1], [1, -2], [2, -2], [0, -1]], np.float32)
        self.f = np.stack([-self.p, self.p])
        self.s = {"orientation": self.o, "z": self.z}
        self.prior = policies(self.z, self.o, self.p, self.f, self.w)
        self.data = simulate(
            self.o, self.prior["chosen"][2], self.prior["pred"][:, 2], self.f, self.w
        )

    def test_distinct_routes(self):
        self.assertTrue(verify(self.data, self.s, self.p, self.f, self.w))
        self.assertEqual(self.data["counts"].ravel().tolist(), [8, 7, 6, 4, 3, 0])
        self.assertEqual(self.data["tokenLayers"][-1, 0], 8 * 43 * 8)
        self.assertTrue((self.data["pred"][0, 1] != self.data["pred"][0, 2]).any())
        self.assertFalse((self.data["pred"][1, 1] != self.data["pred"][1, 2]).any())
        m = metrics(self.data["pred"], self.o > 0, np.ones(4, bool))
        self.assertEqual([a[-1] for a in m["hits"]], [8, 8])

    def test_each_bit_and_count(self):
        for k in self.data:
            a = self.data[k]
            for i in range(a.size):
                a.flat[i] ^= 1
                with self.assertRaises(ValueError):
                    verify(self.data, self.s, self.p, self.f, self.w)
                a.flat[i] ^= 1

    def test_all_exit_and_none(self):
        for v in (0.25, 0.249999999999):
            o = np.full_like(self.o, v)
            prior = policies(self.z, o, self.p, self.f, self.w)
            out = simulate(o, prior["chosen"][2], prior["pred"][:, 2], self.f, self.w)
            self.assertEqual(out["counts"][4, 0], 0 if v == 0.25 else 8)
            self.assertTrue(
                verify(out, {"orientation": o, "z": self.z}, self.p, self.f, self.w)
            )
