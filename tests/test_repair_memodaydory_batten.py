"""BATTEN projection unit tests with small hand tensors."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_batten as bt


@unittest.skipIf(torch is None, "torch")
class Batten(unittest.TestCase):
    def test_only_two_projected_rows_with_bias(self):
        x = torch.arange(10, dtype=torch.float64).reshape(1, 5, 2)
        w = torch.tensor([[1.0, -1.0], [2.0, 1.0]], dtype=x.dtype)
        b = torch.tensor([0.5, -2.0], dtype=x.dtype)
        p = torch.tensor(
            [[[0.2, 0.4, 0.1, 0.2, 0.1], [0.1, 0.1, 0.1, 0.1, 0.1]]], dtype=x.dtype
        )
        cfg = {
            "model_type": "dory2",
            "hidden_act": "relu2",
            "loop_input_mixing": True,
            "layer_types": ["linear_attention", "mlp", "linear_attention"],
            "n_input_layers": 3,
            "n_recurrent_layers": 0,
            "n_output_layers": 0,
        }
        net = bt.Pooled(cfg, {bt.OUT + ".weight": w, bt.OUT + ".bias": b})
        net.pool = p
        expected = p @ (x @ w.T + b)
        torch.testing.assert_close(net.linear(bt.OUT, x), expected)

    def test_missing_rows(self):
        with self.assertRaises(ValueError):
            bt.check({"runs": []})
        self.assertEqual(len(set(bt.order())), 6)
