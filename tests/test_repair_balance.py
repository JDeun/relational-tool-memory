import unittest

import numpy as np
import rtm_repair_balance_verify as run


class BalanceTests(unittest.TestCase):
    def test_relabel(self):
        a = run.data.report()[1]
        run.pairs(a)
        a["paired_report"][16] *= -1
        with self.assertRaises(AssertionError):
            run.pairs(a)

    def test_labels_and_addresses(self):
        a = run.data.report()[1]
        b = run.policy.cohort(a, 1)
        self.assertTrue((b["pair"][1536:] >= 3).all())
        self.assertTrue(b["source"][1536:].min() > 99999)
        self.assertEqual(b["train"].size, 1536)
        self.assertEqual(b["train"].sum(), 0)

    def test_pair_axis(self):
        x = np.zeros((2, 2, 2, 9, 3, 5))
        x[:, :, :, 8, :, :] = [[1] * 5, [3] * 5, [8] * 5]
        y = run.detail.by_arm(x)
        self.assertEqual(y.shape, (2, 2, 2, 9, 5))
        self.assertTrue((y[:, :, :, 8] == 4).all())
        self.assertTrue((y[:, :, :, :8] == 0).all())
        with self.assertRaises(ValueError):
            run.detail.by_arm(x.swapaxes(3, 4))

    def test_pressure_gate(self):
        avg = np.zeros((2, 2, 2, 9, 5))
        avg[0, 0, :, 0, -1] = 0.1
        avg[0, 1, :, 0, -1] = 0.095
        avg[1, 0, :, 0, -1] = 0.15
        avg[1, 1, :, 0, -1] = [0.155, 0.1551]
        flags, unique = run.detail.gates(
            avg, np.ones((2, 2, 4), bool), np.zeros((2, 2, 3)), [0.08760938, 0.14]
        )
        self.assertTrue(flags[0].all())
        self.assertFalse(flags[1, 4])
        self.assertFalse(unique.any())
