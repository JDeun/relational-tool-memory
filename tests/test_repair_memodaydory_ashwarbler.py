import unittest

import rtm_repair_memodaydory_ashwarbler as a


class Assay(unittest.TestCase):
    def test_extremes(self):
        self.assertEqual(a.estimate(0, 8), 1)
        self.assertEqual(a.estimate(8, 8), 0)
        self.assertEqual(a.estimate(53, 64), 0)

    def test_strict(self):
        self.assertEqual(a.recover(10, 2), 6)
        self.assertIsNone(a.recover(10, 0))

    def test_no_informative_history(self):
        self.assertEqual(a.bins(a.Q(0), 1), {0: a.Q(1, 2), 1: a.Q(1, 2)})
