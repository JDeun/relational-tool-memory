"""Synthetic paired-world controls for the shared repair audit."""

import unittest

import numpy as np
from rtm_repair_shared_check import verify


class TestRepairSharedCheck(unittest.TestCase):
    def setUp(self):
        self.exact = np.zeros((2, 5, 2, 3, 10, 12, 4), dtype=bool)
        self.exact[..., :2] = True
        self.joint = self.exact[:, 0, 0, 1]
        self.item = self.exact[:, 0, 0, 0]
        self.joint[..., 2] = True

    def test_ignores_other_inspections_and_updates(self):
        self.exact[:, :, 1] = True
        self.exact[:, :, :, 2] = True
        self.exact[:, 1:, :, 0] = True
        result = verify(self.exact)
        self.assertEqual(set(result), {"candidate", "unique"})
        for flag in result.values():
            self.assertEqual(flag.dtype, np.bool_)
            np.testing.assert_array_equal(flag, [True, True])

    def test_candidate_protection_only_for_clean_and_one_swapped(self):
        self.item[:] = self.joint
        self.item[:, 1, :, 2] = False
        self.item[:, 6:, :, 3] = True
        self.item[0, 2, :5, 3] = True
        self.item[1, 2, :6, 3] = True
        # A loss of 5/192 is permissible, but a loss of 6/192 is not.
        result = verify(self.exact)
        np.testing.assert_array_equal(result["candidate"], [True, False])
        self.assertTrue(result["unique"].all())
        self.item[0, 0, :2, 3] = True
        self.assertFalse(verify(self.exact)["candidate"].any())

    def test_candidate_requires_paired_precision_and_minimum_gain(self):
        self.joint[0, 1, :7] = True
        self.item[0, 1, :7, 1:] = False
        self.joint[0, 1, 7:, 2:] = False
        self.item[0, 1, 7:] = True
        self.assertGreater(self.joint[0, 1].mean() - self.item[0, 1].mean(), 0.2)
        self.item[1, 1, :3, 2] = True
        self.assertFalse(verify(self.exact)["candidate"].any())

    def test_each_reader_and_every_world(self):
        for reader in range(1, 5):
            with self.subTest(reader=reader):
                exact = self.exact.copy()
                exact[0, reader, 0, 1] = self.joint[0]
                exact[1, reader, 0, 1, 6:] = True
                result = verify(exact)
                self.assertFalse(result["unique"].any())
                self.assertTrue(result["candidate"].all())

    def test_equal_world_weights_and_twelve_clusters(self):
        control = self.exact[:, 1, 0, 1]
        control[:] = self.joint
        # One clean-world gain of 1/4 yields 1/16 across worlds, not 1/40.
        control[0, 0, :, 2] = False
        # Repeating a gain on two pairs in all ten patterns is still only two pairs.
        control[1, :, :2, 2] = False
        np.testing.assert_array_equal(verify(self.exact)["unique"], [True, False])

    def test_invalid_outcomes(self):
        for malformed in (self.exact.astype(int), self.exact[..., :-1]):
            with self.assertRaises(ValueError):
                verify(malformed)
