import unittest

import rtm_repair_memodaydory_panther as p


class Fake:
    def choice(self, options):
        return options[1]

    def randrange(self, n):
        return 8


class Location(unittest.TestCase):
    def test_sensors(self):
        self.assertEqual(p.observe(1, -1, Fake()), [1, -1, -1, 1])
        self.assertEqual(p.observe(-1, -1, Fake()), [-1, -1, 1, 1])

    def test_table(self):
        rows = p.collect(Fake(), 2)
        self.assertEqual(len(rows["records"]), 8)
        self.assertEqual([sum(v) for v in zip(*rows["counts"], strict=True)], [2] * 4)
