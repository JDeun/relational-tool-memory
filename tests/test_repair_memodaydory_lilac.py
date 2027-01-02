import unittest

import rtm_repair_memodaydory_lilac as l


class TestLilac(unittest.TestCase):
    def test_layout(self):
        plans = l.schedules(2)
        self.assertEqual(plans["adaptive"], (2,) * 192)
        self.assertEqual(plans["same"][95:97], (0, 3))
        self.assertEqual(plans["cross"][95:97], (1, 2))
        self.assertEqual(plans["uniform"][::48], (0, 1, 2, 3))
        self.assertTrue(all(len(t) == 192 for t in plans.values()))

    def test_bad_choice(self):
        for a in (-1, 4, True, 1.5):
            with self.assertRaises(ValueError):
                l.schedules(a)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            l.collect({"truth": [{}] * 216}, {"selected": []})
