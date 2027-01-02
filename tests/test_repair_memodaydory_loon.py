import unittest

import rtm_repair_memodaydory_loon as l


class Loon(unittest.TestCase):
    def test_deterministic(self):
        a = l.device(1754399, 1752198, 8)
        self.assertEqual(a, l.device(1754399, 1752198, 8))
        for case in a["conditions"].values():
            for raw, truth in zip(case["events"], case["truth"], strict=True):
                self.assertEqual(len(raw), 9)
                self.assertEqual(len(truth), 4)
                if raw[5]:
                    self.assertEqual(raw[4], raw[6])

    def test_units(self):
        with self.assertRaises(ValueError):
            l.device(1, 2, 0)
