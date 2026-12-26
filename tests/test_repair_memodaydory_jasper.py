import unittest

import rtm_repair_memodaydory_jasper as j


class TestJasper(unittest.TestCase):
    def test_missing(self):
        self.assertEqual(j.marks(j.Q(1, 4), j.Q(1)), (j.PRIOR,))

    def test_channel(self):
        self.assertEqual(
            j.marks(j.Q(1, 4), j.Q(1, 2)),
            ((j.Q(3, 8), j.Q(1, 8)), (j.Q(1, 8), j.Q(3, 8)), (j.Q(1, 2),) * 2),
        )

    def test_bayes(self):
        laws = [[(3, 1)], [(2, 6)]]
        self.assertEqual(j.answer(laws, 0, j.PRIOR), j.Q(5, 12))

    def test_perfect(self):
        laws = [[(3, 1)], [(2, 6)]]
        self.assertEqual(j.answer(laws, 0, (j.Q(0), j.Q(1))), j.Q(1, 4))

    def test_weight(self):
        self.assertEqual(j.combined([[(1, 3)], [(5, 4)]], 0, (1, 2)), (11, 11))
