import unittest

import rtm_repair_memodaydory_traverse as tr


class TraverseTests(unittest.TestCase):
    def test_common_steps(self):
        self.assertEqual(
            tr.path((2, 1, 0), (1, 2, 0), (1, 0, 2), (0, 1, 2)), [(0, 2), (1, 2)]
        )
        with self.assertRaises(ValueError):
            tr.path((1, 0), (0, 1), (0, 1), (1, 0))

    def test_future_distinction(self):
        # Equal outputs at 0 and 1 cease to agree after one common edit.
        cases = [(0, 2), (1, 1), (2, 0)]
        result = tr.bound(cases, [0, 0, 1], 3)
        self.assertEqual(result["clique"], [0, 1, 2])
        self.assertEqual(result["minimum_bits"], 2)
        self.assertEqual(result["max_moves"], 1)
        flat = tr.bound(cases, [1, 1, 1], 3)
        self.assertEqual(flat["edges"], 0)
        self.assertIsNone(flat["minimum_bits"])

    def test_nontransitive(self):
        cases = [(i, 5 - i) for i in range(6)]
        masks, _ = tr.graph(cases, [0, 0, 1, 1, 0, 0])
        self.assertFalse(masks[0] & (1 << 5))
        self.assertFalse(masks[5] & (1 << 1))
        self.assertTrue(masks[0] & (1 << 1))

    def test_score(self):
        x = (1, 2, 1, 0, 1, 3)
        y = tr.move(x, 1, 4)
        self.assertEqual(tr.project(x), tr.project(y))
        self.assertEqual(tr.score(x), 9)
        self.assertEqual(tr.score(y), 9)
        self.assertEqual(tr.score(tr.move(y, 5, 2)), -1)
