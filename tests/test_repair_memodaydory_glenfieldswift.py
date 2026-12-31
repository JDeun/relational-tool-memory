import unittest

import rtm_repair_memodaydory_glenfieldswift as f


class Transfer(unittest.TestCase):
    def test_index(self):
        self.assertEqual(f.SEEDS.start + 30000, 271131001)
        self.assertTrue(set(f.SEEDS).isdisjoint(range(271131001, 271131009)))

    def test_frozen(self):
        seed = 271166001
        weights, groups = f.develop(seed + 30000, 2)
        self.assertTrue(1 <= len(groups) <= 4)
        original = f.snapshot(weights)
        params = f.j.h.fit(seed)
        row = f.e.trial(seed, 7, "again", params, weights)
        self.assertEqual(row["scores"]["direct"], row["scores"]["memory"])
        self.assertEqual(original, f.snapshot(weights))
