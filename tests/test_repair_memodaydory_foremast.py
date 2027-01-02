"""FOREMAST. Tiny hand-built convolution and two-layer checks, without timing."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_foremast as fm


def _toy():
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "n_input_layers": 3,
        "n_output_layers": 0,
        "n_recurrent_layers": 0,
        "loop_input_mixing": True,
        "rms_norm_eps": 1e-5,
        "layer_types": ["linear_attention", "mlp", "linear_attention"],
        "linear_num_householder": 2,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 2,
        "linear_value_head_dim": 1,
    }
    w = {
        "model.layers.1.norm.weight": torch.tensor([1.0, 0.8]),
        "model.layers.1.mixer.up_proj.weight": torch.eye(2),
        "model.layers.1.mixer.down_proj.weight": torch.eye(2) / 4,
        "model.layers.2.norm.weight": torch.ones(2),
    }
    p = "model.layers.2.mixer."
    for tag, count in (
        ("v", 4),
        ("k", 4),
        ("q", 2),
        ("a", 2),
        ("b", 4),
        ("z", 2),
        ("out", 2),
    ):
        w[p + tag + "_proj.weight"] = (
            torch.arange(2 * count).float().reshape(count, 2) - 2
        ) / 8
    w[p + "conv1d.weight"] = (torch.arange(40).float().reshape(10, 1, 4) - 17) / 20
    w[p + "dt_bias"] = torch.tensor([-0.5, 1.0])
    w[p + "A_log"] = torch.zeros(2)
    w[p + "norm.weight"] = torch.tensor([0.5, 1.0])
    w[p + "out_proj.bias"] = torch.tensor([0.2, -0.1])
    return cfg, w


@unittest.skipIf(torch is None, "torch")
class Foremast(unittest.TestCase):
    def test_lag_order_and_no_wraparound(self):
        x = torch.tensor([[[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]]])
        taps = torch.tensor([[1.0, 2.0, 3.0, 4.0], [3.0, 0.0, 0.0, -1.0]])
        expected = torch.tensor(
            [[[4.0, -2.0], [11.0, -3.0], [20.0, -4.0], [30.0, 1.0], [40.0, 3.0]]]
        )
        original = x.clone()
        for width in (1, 2, 5):
            both = torch.cat([x[:, :width], -x[:, :width]])
            ref = expected[:, :width]
            torch.testing.assert_close(
                fm.accumulate(both, taps), torch.cat([ref, -ref])
            )
        torch.testing.assert_close(x, original)
        with self.assertRaises(ValueError):
            fm.accumulate(x, taps[:1])

    def test_channel_layout_without_materialized_window(self):
        cfg, w = _toy()
        path = "model.layers.2.mixer."
        x = torch.tensor([[[1.0, 0.0], [0.5, -1.0], [0.0, 1.0]]])
        inputs = torch.cat(
            [
                torch.nn.functional.linear(x, w[path + t + "_proj.weight"])
                for t in "vkq"
            ],
            dim=-1,
        )
        kernel = w[path + "conv1d.weight"][:, 0]
        expected = torch.nn.functional.silu(fm.accumulate(inputs, kernel)).split(
            (4, 4, 2), dim=-1
        )
        net = fm.network(cfg, w, "separate")
        with patch.object(
            torch, "cat", side_effect=AssertionError("unexpected packed projection")
        ):
            actual = net._channels(x, path, (4, 4, 2))
        torch.testing.assert_close(actual, expected)

    def test_stages_and_unpooled_oracle(self):
        cfg, w = _toy()
        oracle = fm.Dory(cfg, {k: v.double() for k, v in w.items()}, fm.recurrent)
        x = torch.arange(20).reshape(2, 5, 2).float() / 10 - 0.8
        params = [
            torch.arange(16).reshape(2, 2, 4).float() / 8,
            torch.ones(2, 3),
            torch.tensor([1.0, -1.0, -0.5, 1.0]),
        ]
        reference = fm.bt.score(oracle, "full", x, params, True)
        for mode in fm.MODES:
            net = fm.network(cfg, w, mode)
            result = torch.empty(2)
            marks = []
            fm.rail._path(net, mode, x, params, result, marks.append)
            self.assertEqual(marks, list(range(5)))
            self.assertFalse(hasattr(net, "pool"))
            torch.testing.assert_close(result.double(), reference, atol=1e-5, rtol=0)

    def test_schedule(self):
        order = list(fm.order())
        self.assertEqual(len(set(order)), 18)
        self.assertEqual(fm.MODES, ("adaptive", "accumulated", "separate"))
        for case in fm.CASES:
            modes = [mode for name, _, mode in order if name == case]
            self.assertEqual(modes[::3], list(fm.MODES))
            for i in range(0, 9, 3):
                self.assertEqual(set(modes[i : i + 3]), set(fm.MODES))
        with self.assertRaises(ValueError):
            fm.network(*_toy(), "tiled")
        with self.assertRaises(ValueError):
            fm.check({"runs": []})
