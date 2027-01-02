import unittest

import rtm_repair_memodaydory_aspen as a


class Aspen(unittest.TestCase):
    def test_teaching(self):
        d = a.prepare(1745199, 4)
        self.assertEqual([sum(row) for row in d["freq"]], [4] * 8)
        self.assertEqual(d["freq"], a.fir.count(d["rows"]))
        self.assertEqual(len(d["policies"]), 9)
        self.assertTrue(all(len(p["targets"]) == 264 for p in d["policies"]))

    def test_empty(self):
        with self.assertRaises(ValueError):
            a.prepare(3, 0)
