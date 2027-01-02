import unittest

import rtm_repair_memodaydory_nightdove as n


class Audits(unittest.TestCase):
    def test_one(self):
        self.assertEqual(n.probe(n.Random(99), 1), 1)
        self.assertEqual(n.probe(n.Random(99), 0), 0)
        with self.assertRaises(ValueError):
            n.apply([1, 0], 0, 1)

    def test_address(self):
        self.assertEqual(n.mix((0, 0, 1, 0), (1, 0, 0.5), 1), ((0.5, 1), 1))

    def test_complement(self):
        self.assertAlmostEqual(sum(n.posterior((0, 1, 1, 1), 0.6)), 1.0)
