import unittest

import rtm_repair_memodaydory_sargas as s


class TestSargas(unittest.TestCase):
    def test_first(self):
        self.assertEqual(s.first(128, 0.25), 5)

    def test_none(self):
        self.assertIsNone(s.first(1, -0.1))

    def test_place(self):
        grid = [
            {name: dict.fromkeys(s.FIELDS, i) for name in s.DEVICES} for i in (0, 1)
        ]
        out = s.aggregate(grid, [(1, 0), (0, 1)])
        self.assertEqual(out["both"]["probe"], 0.5)
        self.assertEqual(out["original"]["net"], 1)

    def test_reject(self):
        with self.assertRaises(ValueError):
            s.aggregate([], [(1, 1)])
