"""Independent hand cases for GAFF edit indexing."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gaff as g


@unittest.skipIf(torch is None, "requires torch")
class Diagnostic(unittest.TestCase):
    def test_unique(self):
        self.assertEqual(
            [v.tolist() for v in g.unique(16)], [[0, 8], [0, 4], [0, 1, 2, 3]]
        )

    def test_order(self):
        t = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=torch.float64)
        op = g.op.Operator(t, -t, t > 0)
        self.assertEqual(g.roll(op).slope.tolist(), [3, 0, 1, 2, 7, 4, 5, 6])
        self.assertRaises(ArithmeticError, g.check_equal, t, -t)
