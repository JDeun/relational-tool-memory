import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_sextant as s


class SextantTest(unittest.TestCase):
    def test_fresh(self):
        self.assertEqual(len(s.SEEDS), 4)
        for offset in (0, 10000000):
            self.assertTrue(set(s.SEEDS).isdisjoint({k + offset for k in s.c.SEEDS}))

    def test_training_only(self):
        with patch.object(s.c, "trial", side_effect=lambda k: k + 1) as fit:
            self.assertEqual(s.train(), {k: k + 1 for k in s.SEEDS})
            self.assertEqual(fit.call_count, 4)

    def test_overlap(self):
        with patch.object(s, "SEEDS", s.c.SEEDS), self.assertRaises(ValueError):
            s.train()
