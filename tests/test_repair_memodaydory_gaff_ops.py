"""Hand tests for signed rank-one edits."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gaff_ops as g


@unittest.skipIf(torch is None, "requires torch")
class Edits(unittest.TestCase):
    def test_force(self):
        x = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        w = g.Weights(
            torch.tensor([1.0, 0.0]),
            None,
            None,
            torch.tensor([0.0, 0.5]),
            torch.tensor(3.0),
        )
        op = g.operator(torch.tensor([[0.5, 1.0], [0.5, 1.0]]))
        result = g.apply(g.start(x), op, w)
        self.assertEqual(result.value.tolist(), [[0.75, 0.5], [0.75, 0.5]])
        self.assertEqual(result.length.tolist(), [3.0, 3.0])

    def test_signed(self):
        x = torch.tensor([[0.6, 0.8]])
        d = torch.tensor([1.0, 0.0])
        w = g.Weights(d, None, None, x.mean(0), torch.tensor(1.0))
        inv = g.operator(torch.tensor([[1.0, -1.0]]))
        keep = g.operator(torch.tensor([[-1.0, 1.0]]))
        state = g.apply(g.start(x), inv, w)
        torch.testing.assert_close(state.value, x * torch.tensor([[-1.0, 1.0]]))
        torch.testing.assert_close(g.apply(state, inv, w).value, x)
        torch.testing.assert_close(g.compose(x @ d, inv, keep), state.value @ d)
        with self.assertRaises(ArithmeticError):
            g.move(x, x @ d, torch.zeros_like(d))

    def test_ridge(self):
        for n, d in ((3, 5), (5, 3)):
            x = torch.eye(n, d, dtype=torch.float64)
            y = torch.ones(n, dtype=x.dtype)
            expected = torch.linalg.solve(
                x.T @ x + 0.1 * torch.eye(d, dtype=x.dtype), x.T @ y
            )
            torch.testing.assert_close(g.ridge(x, y), expected)
