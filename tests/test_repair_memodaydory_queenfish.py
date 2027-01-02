import unittest

import rtm_repair_memodaydory_queenfish as f


class Queenfish(unittest.TestCase):
    def test_filter(self):
        self.assertEqual(f.update((2, 4, 7), 1), (71, 774, 216))

    def test_threshold_boundary(self):
        self.assertTrue(f.request("threshold_1_4", 0, (2, 4, 2), 1, 15, 0))
        self.assertFalse(f.request("threshold_0", 1, (2, 2, 1), 0, 15, 0))

    def test_budget(self):
        self.assertEqual([f.block(k) for k in (64, 65, 192, 193)], [0, 1, 2, 3])
        self.assertTrue(f.request("threshold_0", 1, (4, 1, 1), 0, 192, 3))
        self.assertFalse(f.request("threshold_0", 1, (4, 1, 1), 0, 193, 3))
        self.assertFalse(f.request("every_1", 0, (1, 5, 1), 1, 256, 0))

    def test_delays(self):
        row = f.segment_counts(
            [1, 2, 2, 0, 0, 0, 2], [False, False, False, False, True, False, False]
        )
        self.assertEqual(row["segments"], 3)
        self.assertEqual(row["never_hit"], 2)
        self.assertEqual(row["misses_before_first"], 4)

    def test_same_target(self):
        row = f.score([2, 1, 1], [0, 1, 0], [2])
        self.assertEqual((row["fixed"], row["lost"]), (1, 1))

    def test_exclusion(self):
        row = f.gap_summary([3, 2, -1])
        self.assertEqual((row["loo_min"], row["loo_max"]), (1, 5))
