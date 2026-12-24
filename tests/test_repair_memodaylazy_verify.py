"""Lazy-cache audit on synthetic scores and clocks only."""

import unittest

import numpy as np
import rtm_repair_memodaylazy_verify as v


class Audit(unittest.TestCase):
    def setUp(self):
        ix = np.zeros((6, 512, 3, 2, 4, 32), np.uint8)
        ix[0, 0, 1, 1, 1::2, 16] = 26
        self.plan = v.schedule(ix)
        self.grid = np.zeros((3, 3, 9, 16, 16), np.float32)
        self.raw = {
            **self.plan,
            "scores": np.zeros((5, 4, 32, 9, 16), np.float32),
            "entries": np.full((5, 3), 17),
            "build": np.ones((5, 16, 3, 3), np.int64),
            "ns": np.ones((5, 4, 32, 9, 3), np.int64),
        }
        self.raw["ns"][..., :3, 0] = 2
        self.signs = self.raw["scores"] > 0

    def check(self):
        return v.audit(self.raw, self.plan, self.grid, self.signs)

    def test_cost(self):
        result = self.check()
        self.assertTrue(result["valid"])
        self.assertTrue(result["saves"].all())
        self.assertFalse(result["wins"].any())
        self.raw["ns"][..., 0, 0] = 1
        self.raw["build"][:2, :, 0, 0] = 8
        self.raw["ns"][2:4, ..., 3, 0] = 4
        result = self.check()
        self.assertTrue(result["wins"][0])
        self.assertFalse(result["saves"][0])
        self.assertEqual(result["ms"][1, 0, 0], 256 / 1e6)

    def test_entries(self):
        self.raw["entries"][0, 1] -= 1
        with self.assertRaises(AssertionError):
            self.check()

    def test_restore(self):
        self.raw["scores"][0, 3, 16, 1, 0] = -1e-6
        result = self.check()
        self.assertFalse(result["valid"])
        self.assertFalse(result["saves"].any())

    def test_sign(self):
        self.grid[2, 2, 8, 0, 0] = 1e-7
        self.assertFalse(self.check()["valid"])

    def test_cache_hit(self):
        self.raw["scores"][2, 0, 16, 6, 0] = -1e-6
        with self.assertRaises(AssertionError):
            self.check()
