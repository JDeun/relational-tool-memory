"""Fresh synthetic validation of utility maps and controls."""

import unittest

import numpy as np
import rtm_repair_memodayutility_audit as audit
from rtm_repair_memodayutility_fit import fit
from rtm_repair_memodayutility_score import evaluate
from rtm_repair_memodayutility_seal import assemble, select
from rtm_repair_memodayutility_verify import check_table


class Utility(unittest.TestCase):
    def test_paired_calibration(self):
        rng = np.random.default_rng(321)
        grid = rng.standard_normal((2, 2, 7, 3, 9, 16, 16), dtype=np.float32)
        prob = rng.integers(5, size=(2, 2, 16, 16)) / 4
        labels = rng.integers(2, size=(2, 16, 16, 2))
        table = fit(grid, prob, labels)
        np.testing.assert_array_equal(table, audit.fit(grid, prob, labels), strict=True)
        confidence = np.linspace(0.5, 1, 91)
        np.testing.assert_array_equal(
            select(table, confidence), audit.select(table, confidence), strict=True
        )
        unique = np.array([[0, 1, 0.8], [1, -1, 1], [2, 0, 0.5]])
        seal = assemble(grid[0], prob[0], table, unique)
        raw = [{"prob": prob[:1, i], "grid": grid[:1, i]} for i in (0, 1)]
        check_table({**seal, "unique": unique}, raw, table)
        self.assertTrue((seal["ticks"][:, :, 2] == 4).all())
        seal["ticks"][1, 2, 0, 4, 7] = 19
        with self.assertRaises(AssertionError):
            check_table({**seal, "unique": unique}, raw, table)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            select(np.zeros((2, 7, 3, 4, 5, 2)), np.array([0.49]))
        lock = {
            "key": np.zeros((1, 3, 2, 4, 32), int),
            "scores": np.zeros((2, 11, 1, 16, 16)),
            "unique": [None],
        }
        lock["key"][0, 0, 0, 3, 0] = 7
        with self.assertRaises(ValueError):
            evaluate(lock, np.ones((1, 2, 32)), np.ones((16, 16, 2)))
