import unittest

import rtm_repair_memodaydory_lyrebird as l


class Checks(unittest.TestCase):
    def test_switches(self):
        self.assertEqual(
            l.signs([-1, -2, 5, 0]), {"positive": 1, "negative": 2, "tie": 1, "net": 2}
        )

    def test_same_total(self):
        self.assertEqual(l.net({"fixed": 8, "lost": 8}), 0)

    def test_new_seeds(self):
        self.assertEqual(len(set(l.SEEDS)), 16)
        self.assertTrue(set(l.SEEDS).isdisjoint(range(4401201, 4401205)))
