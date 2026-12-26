"""Direct enumeration for previously unseen synthetic joint gates."""

import copy
import unittest

import numpy as np
from rtm_repair_memodaydory_after42_bound import analyze
from rtm_repair_memodaydory_after42_check import exhaustive
from test_repair_memodaydory_after42_bound import _fixture


class TestExhaustive(unittest.TestCase):
    def test_recompute(self):
        rng = np.random.default_rng(78451)
        for i in range(6):
            raw, target, layout = _fixture()
            if i:
                layout = rng.permutation(layout.ravel()).reshape(8, 4)
                raw["ns"][:] = rng.integers(10, 30, raw["ns"].shape)
                raw["peak"][:] = raw["baseline"] + rng.integers(
                    1, 60, raw["peak"].shape
                )
                if i == 3:
                    raw["strong"][11] = True
                if i == 4:
                    raw["baseline"][1, 11] += 100
                    raw["peak"][1, 11] += 100
                if i == 5:
                    raw["ns"][:] = np.iinfo(np.int64).max
            summary = analyze(raw, target, layout)
            self.assertEqual(exhaustive(raw, target, layout, summary), 256)
        for field in ("masks", "minimumMasks", "requiredBatches", "jointPassMasks"):
            corrupted = copy.deepcopy(summary)
            corrupted["families"]["pending"][field] = "bad"
            with self.assertRaisesRegex(ValueError, "mask mismatch"):
                exhaustive(raw, target, layout, corrupted)
