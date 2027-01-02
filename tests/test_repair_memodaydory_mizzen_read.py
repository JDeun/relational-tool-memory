"""MIZZEN hand checks with a two-column fake embedding. No checkpoint or panels."""

import unittest
from types import SimpleNamespace

try:
    import numpy as np
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_mizzen_read as reader


class Toy:
    def __init__(self):
        self.w = {"model.embed_tokens.weight": torch.arange(24).float().reshape(12, 2)}

    def layer(self, x, i):
        return x + (i + 1)

    def encode(self, s, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        return SimpleNamespace(ids=list(map(int, s)))


@unittest.skipIf(torch is None, "requires torch")
class MizzenRead(unittest.TestCase):
    def test_layout(self):
        a, b, c, d = [["2", "3", str(j), "5"] for j in range(4, 8)]
        rows = [[a, b], [b, a], [d, c], [c, d]]
        parts, lookup, y = reader._layout(rows, [[1, 0], [0, 1]], n=2, unique=2)
        self.assertEqual(len(parts), 4)
        np.testing.assert_array_equal(lookup, [[0, 1], [1, 0], [2, 3], [3, 2]])
        self.assertEqual(y.tolist(), [1, -1])
        with self.assertRaises(ValueError):
            reader._layout(rows, [[1, 0], [1, 0]], n=2, unique=2)
        with self.assertRaises(ValueError):
            reader._layout(rows[:2] * 2, [[1, 0], [0, 1]], n=2, unique=2)

    def test_spans(self):
        toy = Toy()
        h, cost = reader._batch(
            toy, toy, [["2", "3", "45", "678"], ["2", "3", "4", "5"]]
        )
        self.assertEqual(cost.tolist(), [[8, 8, 2, 3], [5, 8, 1, 1]])
        self.assertEqual(h[-1][0, :, :, 0].tolist(), [[9, 10], [14, 16]])
        self.assertEqual(h[-1][1, :, :, 0].tolist(), [[8, 8], [10, 10]])
        for layer, offset in ((0, 1), (2, 6), (4, 15)):
            torch.testing.assert_close(h[layer], h[-1] + offset)

    def test_product(self):
        # Orthogonal kernel rows from a sign change. The third piece has
        # zero correlation with both training rows after one factor vanishes.
        x = torch.tensor([[[[1]], [[1]]], [[[-1]], [[-1]]], [[[1]], [[-1]]]])
        pred = reader._predict(x, torch.tensor([1.0, -1.0], dtype=torch.float64))
        torch.testing.assert_close(pred, torch.tensor([1 / 1.1, -1 / 1.1, 0.0]))

    def test_basis_and_write(self):
        x = torch.tensor([[3.0, 4.0], [-3.0, 4.0], [500.0, -100.0]])
        center, direction = reader._basis(x, torch.tensor([1.0, -1.0]))
        self.assertEqual(center.tolist(), [0, 4])
        self.assertEqual(direction.tolist(), [2.5, 0])
        g = torch.tensor([[1.0, 0.0, -1.0, 0.5]], dtype=torch.float64)
        h = reader.write(Toy(), center, direction, g)
        self.assertEqual(h.dtype, torch.float32)
        self.assertEqual(h[0, :, 0].tolist(), [7.5, 5, 2.5, 6.25])
        self.assertEqual(h[0, :, 1].tolist(), [9] * 4)
