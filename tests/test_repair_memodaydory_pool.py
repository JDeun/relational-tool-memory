"""Synthetic feasibility tests without a checkpoint or a model panel."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_pool as pool


def fixture():
    s = np.zeros((20, 8, 4, 2), np.float32)
    shared = np.indices((8, 4))[1] == 0
    s[[4, 9], :, 0, :] = [-2, 2]
    s[12, :, 0] = [2, -1]
    truth = np.zeros((8, 4, 2), bool)
    truth[:5, 0] = True
    return s, shared, truth


class Pool(unittest.TestCase):
    def test_strict_threshold(self):
        poses = ((1, 1), (0, 0))
        self.assertEqual(pool._verified(((-1, 1), (-2, 2)), poses), (4, 4, 2, 2))
        self.assertEqual(pool._verified(((-2, 1), (-1, 2)), poses), (4, 2, 2, 0))
        self.assertEqual(pool._verified(((0, 1), (-1, 0)), poses), (4, 4, 4, 4))
        self.assertEqual(pool._verified(((0, 0), (1, 2)), poses), (0, 0, 0, 0))

    def test_symmetric_and_repeated(self):
        x = ((-2, 1), (-1, 2), (-1, 2), (1, 0)) * 2
        y = ((1, 1), (0, 0), (1, 0), (0, 0)) * 2
        expected = pool._verified(x, y)
        self.assertEqual(expected, (14, 10, 10, 2))
        self.assertEqual(
            pool._verified(tuple((b, a) for a, b in reversed(x)), y[::-1]), expected
        )
        self.assertEqual(
            pool._verified(tuple((2**300 * a, 2**300 * b) for a, b in x), y), expected
        )

    def test_exact_float_conversion(self):
        lo = np.nextafter(np.float32(0), np.float32(1))
        hi = np.finfo(np.float32).max
        vals = np.array([[lo, -0.0], [-hi, 1.5]], np.float32)
        (a, b), (c, d) = pool._integers(vals)
        self.assertEqual((a, b), (1, 0))
        self.assertEqual(c, -int(hi) * 2**149)
        self.assertEqual(d, 3 * 2**148)

    def test_synthetic_targets(self):
        x, shared, truth = fixture()
        r = pool.compare(x, shared, truth)
        self.assertEqual(r["candidateHits"], 56)
        self.assertEqual(r["candidateSharedHits"], 8)
        for arm in ("4", "9"):
            t = r["comparisons"][arm]
            self.assertEqual(t["correct"]["shared"], [16, 10, 10, 6])
            self.assertEqual(t["correct"]["total"], [64, 58, 58, 54])
            self.assertEqual(t["reproduce12"]["shared"], [8] * 4)
            self.assertEqual(t["reproduce12"]["splitTargets"], 8)
        json.dumps(r, allow_nan=False)

    def test_invalid_shapes_and_mean_path(self):
        x, shared, truth = fixture()
        with self.assertRaises(ValueError):
            pool.compare(x[:-1], shared, truth)
        x[18, 4, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "common"):
            pool.compare(x, shared, truth)
        x[18, 4, 1, 1] = 1
        with self.assertRaisesRegex(ValueError, "unselected"):
            pool.compare(x, shared, truth)
        for bad in ((True, 0), (0, 1.0), (0,), "1"):
            with self.assertRaises(ValueError):
                pool.bounds((bad,), ((0, 1),))
        with (
            patch("rtm_repair_memodaydory_poolcheck.verify", return_value=(0, 0, 0)),
            self.assertRaises(ArithmeticError),
        ):
            pool._verified(((1, 2),), ((1, 1),))

    def test_requires_prior_record(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(FileNotFoundError):
                pool.physical(root, "x", "y")
            for name in ("check.json", "detail.json"):
                (root / name).write_text("{}")
            with self.assertRaisesRegex(ValueError, "independently"):
                pool.physical(root, "x", "y")
