"""Fixed-action memory use, tie behavior and observation equivalence."""

import unittest

import numpy as np
from rtm_repair_memodaycompact_audit import _posterior
from rtm_repair_memodaycompact_data import read
from rtm_repair_memodaycompact_kernel import compile_new
from rtm_repair_memodaycompact_measure import verify_full
from rtm_repair_memodayplanlookup_plan import table


class Compact(unittest.TestCase):
    def test_exact_under_overlapping_priors(self):
        rng = np.random.default_rng(1007)
        old = rng.choice([-1, 1], size=32)
        order = rng.permutation(32)[:8]
        masks = np.tile(np.arange(32) < 19, (2, 1))
        for now in (old, -old, rng.choice([-1, 1], size=32)):
            result = compile_new(old, now, order, masks)
            self.assertEqual(result.nbytes, 1024)
            posterior = _posterior(old, now, order, masks)
            np.testing.assert_array_equal(
                np.unpackbits(result, axis=1, bitorder="little"), posterior > 0
            )
        with self.assertRaises(ValueError):
            compile_new(old, old, np.zeros(8, int), masks)

    def test_bad_bit(self):
        sites = np.arange(8)
        old = np.ones(32, int)
        masks = np.stack([np.arange(32) < 16, np.arange(32) % 2 == 1])
        result = compile_new(old, -old, sites, masks)
        votes = table(old, -old, sites, masks)
        total = np.stack((np.ones(32, int), -old))
        verify_full(np.arange(32), total, votes, result)
        result[255, 3] ^= 128
        with self.assertRaises(AssertionError):
            verify_full(np.arange(32), total, votes, result)

    def test_saved(self):
        self.assertTrue(read(9419)["reproduced"])
        self.assertTrue(read(9418)["restored"])
