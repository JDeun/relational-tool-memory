import unittest

import numpy as np
import rtm_carry_online_budget_routed_transfer_score as trial


class RoutedTest(unittest.TestCase):
    def test_only_routed_internal_changes(self):
        x = np.zeros((3, 2, 5, 2, 11, 2))
        doc = {"signals": np.zeros((3, 5, 6, 11, 2))}
        g = np.broadcast_to(np.arange(3)[:, None, None, None] + 1, (3, 5, 11, 2))
        new, reads = trial.replace(doc, x, g)
        np.testing.assert_array_equal(reads[:, 1, :, 0], g)
        self.assertFalse(reads[:, 0].any())
        self.assertFalse(reads[:, 1, :, 1].any())
        np.testing.assert_array_equal(new["signals"][2, :, 0], g[0])
        self.assertFalse(new["signals"][:2].any())
        self.assertFalse(new["signals"][2, :, 1:].any())
        self.assertFalse(doc["signals"].any() or x.any())

    def test_changed_direct_is_rejected(self):
        x = np.zeros((4, 2, 128, 2, 3, 7))
        old = {"jack": x.copy()}
        trial.check(old, {"results": {}}, x)
        x[0, 0, 0, 0, 2, 0] = 0.001
        trial.check(old, {"results": {}}, x)
        x[0, 0, 0, 0, 2, 1] = 0.001
        with self.assertRaises(AssertionError):
            trial.check(old, {"results": {}}, x)
