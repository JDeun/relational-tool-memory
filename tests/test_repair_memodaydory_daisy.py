import unittest

import rtm_repair_memodaydory_daisy as d


class TestDaisy(unittest.TestCase):
    def test_tie(self):
        self.assertEqual(d.choose([1, 1, 1, 1]), [0, [-1]])

    def test_known_role(self):
        w = [0, 0, 1, 1]
        self.assertEqual(d.choose(w), [2, [-1, 1]])
        self.assertEqual(d.grade(w, [2, [-1, 1]]), (2, 2))

    def test_missing(self):
        self.assertEqual(d.evaluate(0)["hit"], d.Q(3, 4))
        with self.assertRaises(ValueError):
            d.posterior(0, 2, 1)

    def test_prior(self):
        self.assertEqual(d.posterior(0, 0, 0), (3, 1, 1, 3))
