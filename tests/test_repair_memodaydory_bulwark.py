"""Hand-constructed posterior decisions for BULWARK."""

import unittest

import rtm_repair_memodaydory_bulwark as b


class TestBulwark(unittest.TestCase):
    def test_bits(self):
        self.assertEqual(
            [b.bits(n) for n in (1, 2, 3, 4, 5, 16, 17, 64)], [0, 1, 2, 2, 3, 4, 5, 6]
        )
        with self.assertRaises(ValueError):
            b.bits(0)

    def test_ties(self):
        word, actions = b.winners([10, 0, 0, 0], [0, 0, 0, 10])
        self.assertEqual(word, (0, 0, 0, 3, 3))
        self.assertEqual(actions, ((0,), (0,), (0, 1), (1,), (1,)))

    def test_book(self):
        w = (1, 2, 3, 4, 5)
        v = (1, 2, 3, 4, 6)
        codes, table = b.dictionary([v, w, v])
        self.assertEqual(codes, {w: 0, v: 1})
        self.assertEqual(table, 0x6432154321)
        self.assertEqual(b.recover(table, 5, 1, 4), 6)
        self.assertEqual(b.verify([w, v, v]), (1, 2, 75))

    def test_true_conflict(self):
        x = b.winners([10, 0, 0, 0], [0, 0, 0, 10])
        y = b.winners([10, 0, 0, 0], [10, 0, 0, 0])
        self.assertEqual(set(b.conflict({(1, 1): x, (3, 3): y})), {5, 6})

    def test_common_action(self):
        x = b.winners([10, 0, 0, 0], [0, 0, 0, 10])
        y = b.winners([10, 0, 0, 10], [10, 0, 0, 10])
        self.assertEqual(b.conflict({(1, 1): x, (3, 3): y}), {})
