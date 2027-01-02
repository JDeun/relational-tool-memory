import unittest

import rtm_repair_memodaydory_kodkod as k


class History(unittest.TestCase):
    def test_matrix(self):
        rows = [
            {"id": 0, "address": 1, "reports": [1, -1, 1, -1]},
            {"id": 1, "address": 0, "reports": [1, -1, 1, -1]},
        ]
        self.assertEqual(k.aggregate(rows)[10], [1, 1, 0, 0])
        with self.assertRaises(ValueError):
            k.aggregate(rows[::-1])

    def test_no_truth_in_reports(self):
        class Coin:
            def choice(self, options):
                return options[0]

            def randrange(self, stop):
                return 8

        self.assertEqual(k.observe(Coin(), 1, 1), (1, 1, 1, -1))
        x = k.collect(Coin(), 1)
        self.assertEqual(sum(map(sum, x["counts"])), 4)
        self.assertEqual(set(x["records"][0]), {"id", "reports", "address"})

    def test_prior(self):
        self.assertEqual(k.aggregate([]), [[0] * 4 for _ in range(16)])
