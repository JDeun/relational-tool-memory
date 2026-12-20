"""Synthetic tests of source-aware repair gates without held model outputs."""

import unittest

import numpy as np
from rtm_repair_source_check import verify


class TestRepairSourceCheck(unittest.TestCase):
    def setUp(self):
        self.exact = np.zeros((2, 5, 4, 28, 12, 4), dtype=bool)
        self.exact[..., :2] = True
        self.item = self.exact[:, 0, 0]
        self.all_cases = self.exact[:, 0, 1]
        self.joint = self.exact[:, 0, 3]
        self.joint[..., 2] = True

    def test_policy_roles_and_independent_gates(self):
        self.exact[:, :, 2] = True
        self.item[:, 8:16] = True
        self.all_cases[:, :8] = True
        result = verify(self.exact)
        self.assertEqual(set(result), {"candidate", "unique"})
        for flag in result.values():
            self.assertEqual(flag.dtype, np.bool_)
            np.testing.assert_array_equal(flag, [True, True])
        self.all_cases[0, 8:12] = self.joint[0, 8:12]
        self.item[1, 4:8] = self.joint[1, 4:8]
        result = verify(self.exact)
        self.assertFalse(result["candidate"].any())
        self.assertTrue(result["unique"].all())

    def test_full_swap_gain_brackets_twenty_percent(self):
        # The two backbones gain 38 and 39 correct decisions out of 192.
        self.item[:, 4, :11, 2] = True
        self.item[:, 4, 11, 1] = False
        self.item[1, 5, 11, 1] = False
        np.testing.assert_array_equal(verify(self.exact)["candidate"], [False, True])

    def test_two_paired_standard_errors_is_not_enough(self):
        self.joint[:, 8:12] = True
        self.all_cases[:, 8:12] = True
        # Pair gains [9,9,3,3,0,...] / 16 have mean 0.125 and SE 0.0625.
        self.all_cases[:, 8:11, :2, 1:] = False
        self.all_cases[:, 8, 2:4, 1:] = False
        self.all_cases[1, 8, 4, 3] = False
        np.testing.assert_array_equal(verify(self.exact)["candidate"], [False, True])

    def test_candidate_loss_limits(self):
        self.item[:, 16:] = self.joint[:, 16:]
        # 17 losses out of 576 are allowed, 18 are not.
        self.item[:, 16, :, 3] = True
        self.item[:, 17, :5, 3] = True
        self.item[1, 17, 5, 3] = True
        np.testing.assert_array_equal(verify(self.exact)["candidate"], [True, False])
        self.item[0, :4] = True
        self.assertFalse(verify(self.exact)["candidate"].any())

    def test_five_equal_worlds_and_twelve_independent_pairs(self):
        reader = self.exact[:, 1, 3]
        reader[:] = self.joint
        # Gain 3/16 in clean alone is 3/80 overall, not 3/112.
        reader[0, :3, :, 2] = False
        # Repeated gains on just two pairs fail the paired SE criterion.
        reader[1, :, :2, 2] = False
        np.testing.assert_array_equal(verify(self.exact)["unique"], [True, False])

    def test_each_direct_reader_and_world_specific_harm(self):
        for reader in range(1, 5):
            with self.subTest(reader=reader):
                exact = self.exact.copy()
                exact[0, reader, 3] = self.joint[0]
                exact[1, reader, 3, 12:16] = True
                result = verify(exact)
                self.assertFalse(result["unique"].any())
                self.assertTrue(result["candidate"].all())

    def test_invalid_table(self):
        for bad in (self.exact.astype(int), self.exact[:, :, :, :-1]):
            with self.assertRaises(ValueError):
                verify(bad)
