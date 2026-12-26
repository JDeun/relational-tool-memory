import unittest

import rtm_repair_memodaydory_magnesium as m
import torch


class Magnesium(unittest.TestCase):
    def setUp(self):
        self.z = (1, 1, -1, -1, 1, -1)
        self.weights = torch.eye(6, 24, dtype=torch.float64)
        self.book = m.Ledger(self.z, self.weights)

    def test_features(self):
        result = m.features(torch.tensor([[3, -3, 0]]))
        self.assertEqual(result.dtype, torch.float64)
        self.assertEqual(result.tolist(), [[1, -1, 0, -1, 0, 0]])

    def test_flip(self):
        saved = self.book.matrix
        self.book.flip(1)
        self.assertIs(saved, self.book.matrix)
        self.assertEqual(self.book.sums, (0, -2, 0))
        self.assertEqual(saved.flatten()[:6].tolist(), [0, -2 / 3, 0, 0, 0, 0])
        self.assertEqual(self.book.events[1].first, self.book.original[1].first)

    def test_alias(self):
        self.book.copy()
        self.assertEqual(self.book.updates, 0)
        self.book.flip(4)
        self.assertEqual(self.book.sums, (2, -2, -2))
        self.assertIs(self.book.resolve(6), self.book.events[4])
        self.assertNotEqual(self.book.resolve(6), self.book.original[4])
        self.book.undo()
        self.assertEqual(self.book.resolve(6), self.book.original[4])

    def test_multiple_undo(self):
        original = self.book.matrix.clone()
        self.book.flip(2)
        self.book.append_j(-1)
        self.book.copy()
        self.assertEqual(self.book.sums, (2, 0, -1))
        edited = self.book.matrix.clone()
        for _ in range(3):
            self.book.undo()
        torch.testing.assert_close(self.book.matrix, original, atol=1e-12, rtol=0)
        self.assertEqual(tuple(self.book.events), self.book.original)
        for _ in range(3):
            self.book.redo()
        torch.testing.assert_close(self.book.matrix, edited, atol=1e-12, rtol=0)

    def test_branch(self):
        self.book.append_j(-1)
        self.book.undo()
        self.book.append_j(1)
        self.assertEqual(self.book.sums, (2, -2, 1))
        with self.assertRaises(IndexError):
            self.book.redo()

    def test_invalid_input(self):
        with self.assertRaises(IndexError):
            self.book.flip(6)
        with self.assertRaises(ValueError):
            self.book.append_j(0)
