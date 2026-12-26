"""Synthetic checks of direction-gate pair accounting."""

import unittest

import numpy as np
from rtm_repair_memodaydory_orient import evaluate


class OrientationGates(unittest.TestCase):
    def setUp(self):
        self.order = np.random.default_rng(61388).permutation(32).reshape(8, 4)
        ctx = self.order // 4
        first = ctx % 2 == 0
        self.conflict = self.order // 2 % 2 == ctx // 2 % 2
        self.y = np.stack([first, first ^ self.conflict], axis=-1).ravel()
        self.base = np.where(self.y, 2.0, -2.0)
        s = np.tile(self.base, (2, 5, 1))
        s[:, 1:3, 1::2] *= -1
        self.bank = {"scores": s, "moves": np.ones((2, 5, 64, 4))}

    def report(self):
        return evaluate(self.bank, self.y, self.order, self.base)

    def test_types_and_folds(self):
        d = self.report()
        self.assertTrue(d["primary"])
        self.assertEqual(d["hits"][1], [64, 32, 32, 64, 64])
        self.assertEqual(d["changed"][1][0], [16, 0])
        self.assertEqual(d["changed"][1][1], [0, 16])
        self.assertEqual(d["languages"][1][2], [16, 16])
        self.assertEqual(d["situations"][1][0], [8] * 8)
        self.assertEqual(d["harmed"][1][1], 32)
        self.assertEqual(d["cosine"][0], [1.0, 1.0])

    def test_require_both_direction_controls_and_invariant_safety(self):
        self.bank["scores"][1, 1] = self.base
        self.assertFalse(self.report()["primary"])
        self.bank["scores"][1, 1] = self.bank["scores"][1, 2]
        fixed = np.repeat(~self.conflict.ravel(), 2)
        self.bank["scores"][1, 1, fixed] = self.base[fixed]
        self.assertTrue(self.report()["primary"])
        self.bank["scores"][1, 0, np.flatnonzero(fixed)[0]] *= -1
        self.assertFalse(self.report()["primary"])
        self.assertTrue(self.report()["consistent"][0])

    def test_translation_mismatch(self):
        self.y[3] ^= True
        with self.assertRaises(AssertionError):
            self.report()
