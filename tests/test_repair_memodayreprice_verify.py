"""Fault injection for the independent fixed-prefix audit."""

import unittest

import numpy as np
import rtm_repair_memodayreprice_verify as v


class Replay(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "steps": np.zeros((4, 32), np.uint8),
            "buildOrder": np.zeros((5, 16, 3), np.uint8),
            "order": np.zeros((5, 4, 32, 6), np.uint8),
        }
        self.grid = np.zeros((3, 3, 9, 16, 16), np.float32)
        self.raw = {
            **self.plan,
            "table": np.zeros((5, 16, 3, 27, 16), np.float32),
            "scores": np.zeros((5, 4, 32, 6, 16), np.float32),
            "retained": np.full(5, 82944, np.int64),
            "inputBytes": np.asarray(10, np.int64),
            "build": np.ones((5, 16, 3, 3), np.int64),
            "ns": np.ones((5, 4, 32, 6, 3), np.int64),
        }
        self.raw["ns"][..., :3, 0] = 2
        self.lock = {k: self.raw[k] > 0 for k in ("table", "scores")}

    def run_audit(self):
        return v.audit(self.raw, self.plan, self.grid, self.lock, 10)

    def test_median_of_totals(self):
        build, reads = self.raw["build"], self.raw["ns"]
        build[:2, :, 0, 0] = 4
        reads[2:4, :, :, 3, 0] = 3
        ms, _, saves, wins = v.prices(build, reads)
        self.assertEqual(ms[3, 0, 0], 192 / 1e6)
        self.assertNotEqual(ms[3, 0, 0], ms[1, 0, 0] + ms[2, 0, 0])
        self.assertTrue(saves.all())
        self.assertFalse(wins.any())

    def test_copy_exact(self):
        self.raw["scores"][0, 0, 0, 3, 0] = -1e-7
        with self.assertRaises(AssertionError):
            self.run_audit()

    def test_sign_and_rollback(self):
        self.assertTrue(self.run_audit()["valid"])
        self.raw["scores"][0, 0, 0, 0, 0] = 1e-7
        with self.assertRaises(AssertionError):
            self.run_audit()
        self.lock["scores"][0, 0, 0, 0, 0] = True
        result = self.run_audit()
        self.assertFalse(result["restored"])
        self.assertEqual(result["flips"][0], 1)
        self.assertFalse(result["saves"].any())

    def test_storage(self):
        self.raw["inputBytes"] += 1
        with self.assertRaises(AssertionError):
            self.run_audit()

    def test_unqueried_bank(self):
        self.grid[2, 2, 8, 5, 0] = -1
        result = self.run_audit()
        self.assertFalse(result["valid"])
        self.assertEqual(result["tableErrors"][2], 1)
        self.assertTrue(result["restored"])
