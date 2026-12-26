import unittest

import rtm_repair_memodaydory_lotus as l


class TestPopulation(unittest.TestCase):
    def test_moments(self):
        pairs = l.population((1, 0, -1))
        self.assertEqual(sum(r for r, _ in pairs), 4)
        self.assertEqual(sum(r * t for r, t in pairs), -4)

    def test_per_sensor(self):
        self.assertEqual(sum(l.read(1, -1, 0, i) for i in range(4)), 2)
        self.assertEqual(sum(l.read(1, -1, 1, i) for i in range(4)), -2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            l.population((5, 5, 3))
