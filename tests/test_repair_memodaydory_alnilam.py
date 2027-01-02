import unittest

import rtm_repair_memodaydory_alnilam as a


class TestCommon(unittest.TestCase):
    def test_robust(self):
        self.assertEqual(a.select({1: (5, 0), 2: (0, 5), 3: (3, 3)})["robust"], 3)

    def test_average(self):
        self.assertEqual(a.select({1: (8, 0), 2: (4, 5)})["average"], 2)

    def test_conflict(self):
        v = a.select({0: (7, 0), 1: (0, 8)})
        self.assertEqual((v["now"], v["next"]), (0, 1))

    def test_pool(self):
        p, q = map(a.signed_totals, ([2, 1, 0, 2], [0, 3, 1, 3]))
        self.assertEqual(a.value((1,), [(p, q)], max), (16,))

    def test_identical(self):
        self.assertEqual(set(a.select({1: (9, 5), 2: (9, 5)}).values()), {1})
