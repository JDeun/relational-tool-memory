import unittest

import rtm_repair_memodaydory_icefish as m


class SmallChecks(unittest.TestCase):
    def test_direction(self):
        self.assertEqual(m.classify((2, -5, 1)), (0, -1, 0))
        self.assertEqual(m.classify((-2, 3, 2)), (-1, 1, 1))
        with self.assertRaises(ValueError):
            m.classify((3, -1, 2))

    def test_weight_order(self):
        self.assertEqual(m.compare([0, 0], [0, 0]), 0)
        self.assertEqual(m.compare([1, 0], [0, 1]), 1)
        self.assertEqual(m.compare([1, 0], [0, 3]), -1)

    def test_symmetric_prior(self):
        marg, overlap = m.masses((0, 0, 0))
        self.assertEqual(set(marg), {m.TOTAL // 2})
        row, counts, f, g, free = m.first_case(1, marg, overlap)
        self.assertEqual((f, g), (0, 0))
        self.assertEqual(free[0], free[1])
        self.assertEqual(row["marginal_ties"], row["preview"])
        self.assertEqual(counts["second_strict"], 0)
        self.assertGreater(counts["second_tie_gain"], 0)

    def test_preview_bound(self):
        marg, overlap = m.masses((3, 1, -2))
        self.assertEqual(marg[1], 11 * 256)
        self.assertEqual(overlap[0][1], 0)
        row, _, _, _, _ = m.first_case(3, marg, overlap)
        for label in ("marginal_ties", "joint_second", "first_ties"):
            self.assertGreaterEqual(m.compare(row["joint"], row[label]), 0)
            self.assertGreaterEqual(m.compare(row[label], row["separate"]), 0)
        self.assertGreaterEqual(m.compare(row["preview"], row["joint"]), 0)
