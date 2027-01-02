import unittest

import rtm_repair_memodaydory_pine as p


class Pine(unittest.TestCase):
    def setUp(self):
        self.row = (1, -1, 1, 1, -1, -1, -1, -1, -1, 1)
        self.l = p.Ledger([self.row, self.row, (-1,) * 10])

    def test_bit_order(self):
        self.assertEqual(p.cell(self.row), (5, 65))
        self.assertEqual(self.l.counts[5][65], 2)
        self.assertEqual(self.l.counts[0][0], 1)
        self.assertEqual(self.l.counts, p.rebuild(self.l.original))

    def test_alias_and_original(self):
        a = self.l.copy(1)
        b = self.l.copy(a)
        self.l.flip(b, 3)
        self.assertEqual(self.l.resolve(a), self.l.resolve(1))
        self.assertEqual(self.l.original[1], self.row)
        self.assertEqual(self.l.resolve(0), self.row)
        self.assertEqual(self.l.counts[5][1], 1)
        self.assertEqual(sum(map(sum, self.l.counts)), 3)

    def test_restore(self):
        alt = self.l.copy(0)
        self.l.flip(0, 9)
        self.l.flip(alt, 0)
        self.assertEqual(self.l.counts[1][64], 1)
        self.assertEqual(self.l.counts[5][65], 1)
        altered = p.snapshot(self.l)
        self.l.undo()
        self.l.undo()
        self.assertEqual(self.l.counts, p.rebuild(self.l.original))
        self.assertEqual(self.l.resolve(alt), self.row)
        self.l.redo()
        self.l.redo()
        self.assertEqual(p.snapshot(self.l), altered)

    def test_branch(self):
        self.l.flip(1, 0)
        self.l.undo()
        self.l.flip(1, 5)
        with self.assertRaises(IndexError):
            self.l.redo()
        self.assertEqual(self.l.counts, p.rebuild(self.l.current))

    def test_invalid_edit(self):
        before = p.snapshot(self.l)
        for col in (1, 2, 10, -1):
            with self.assertRaises(ValueError):
                self.l.flip(0, col)
        with self.assertRaises(IndexError):
            self.l.copy(-1)
        with self.assertRaises(IndexError):
            self.l.resolve(3)
        self.assertEqual(before, p.snapshot(self.l))

    def test_validate(self):
        with self.assertRaises(ValueError):
            p.Ledger([(1,) * 9 + (0,)])
        with self.assertRaises(ValueError):
            p.Ledger([(1,) * 9])
