"""Distinct checks must not relax input validation or change payloads."""

import unittest

import numpy as np
from rtm_repair_memodaycompact_kernel import compile_new
from rtm_repair_memodaydistinct_measure import read
from rtm_repair_memodaydistinct_verify import reject_duplicates


class Distinct(unittest.TestCase):
    def test_duplicates(self):
        reject_duplicates()

    def test_consistency(self):
        rng = np.random.default_rng(982)
        old, now = rng.choice([-1, 1], size=(2, 32))
        masks = rng.random((2, 32)) < 0.5
        for dtype in (np.int64, np.int16, np.uint8):
            order = rng.permutation(32)[:8].astype(dtype)
            np.testing.assert_array_equal(
                compile_new(old, now, order, masks),
                compile_new(old, now, order, masks, use_set=True),
            )
            order[-1] = 33
            for mode in (False, True):
                with self.assertRaises(ValueError):
                    compile_new(old, now, order, masks, use_set=mode)

    def test_saved(self):
        self.assertTrue(read(9425)["reproduced"])
