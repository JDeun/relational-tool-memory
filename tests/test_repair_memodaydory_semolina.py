import unittest

import rtm_repair_memodaydory_semolina as s


class TestEdges(unittest.TestCase):
    def test_inner_difference(self):
        g = [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        same = s.detector(g)
        self.assertFalse(same(0, 0, 2, 2))
        self.assertTrue(same(1, 1, 1, 1))
        self.assertTrue(same(0, 2, 2, 2))

    def test_no_calls(self):
        self.assertEqual(list(s.terminals([[1, 1], [1, 1]], "wire")), [(0, 0, 0, 0, 1)])

    def test_tiny(self):
        out = s.evaluate([[0, 0], [1, 1]])["plans"]
        self.assertEqual(out["role"]["pairs"], [1] * 5)
        self.assertEqual(out["wire"]["pairs"], [2] * 5)
