"""Hand-constructed layer 1. No learned or evaluation data."""

import unittest

import rtm_repair_memodaydory_woodstar as s
import torch

D = torch.float64


def layer():
    net = s.c.g.Dory(
        {
            "model_type": "dory2",
            "hidden_act": "relu2",
            "loop_input_mixing": True,
            "n_input_layers": 2,
            "n_recurrent_layers": 0,
            "n_output_layers": 0,
            "layer_types": ["linear_attention", "mlp"],
            "rms_norm_eps": 1e-5,
        },
        {
            "model.layers.1.norm.weight": torch.tensor(
                [2, 1, 1, 1, 1, 1, 1, 1], dtype=D
            ),
            "model.layers.1.mixer.up_proj.weight": torch.zeros(13, 8, dtype=D),
            "model.layers.1.mixer.down_proj.weight": torch.zeros(8, 13, dtype=D),
        },
    )
    up = net.w["model.layers.1.mixer.up_proj.weight"]
    down = net.w["model.layers.1.mixer.down_proj.weight"]
    up[0, 1], up[1, 0] = 1, 1
    down[2, 0], down[2, 1] = -1, 2
    ridge = torch.zeros(9, dtype=D)
    ridge[2] = 1
    return net, s.prepare(net, ridge)


class TestWoodstar(unittest.TestCase):
    def test_bounds_and_stopping(self):
        net, terms = layer()
        self.assertEqual(terms.upper[:3].tolist(), [64, 0, 0])
        self.assertEqual(terms.lower[:3].tolist(), [-8, -8, 0])
        h = torch.eye(8, dtype=D)[[0, 1, 0, 1, 1]]
        direct = torch.tensor([9, -65, -1, 1, -1], dtype=D)
        prediction, used, fallback = s.selective(net, terms, h, direct)
        self.assertEqual(used.tolist(), [0, 0, 1, 2, 1])
        self.assertEqual(fallback, 0)
        self.assertEqual(prediction.tolist(), [True, False, True, False, False])
        reference = direct + net.layer(h[:, None], 1)[:, 0, 2]
        torch.testing.assert_close(
            s.full(net, terms, h, direct), reference, rtol=0, atol=1e-12
        )

    def test_tie_and_empty(self):
        net, terms = layer()
        for n in [0, 1]:
            h = torch.zeros(n, 8, dtype=D)
            prediction, used, fallback = s.selective(
                net, terms, h, torch.zeros(n, dtype=D)
            )
            self.assertEqual(used.tolist(), [13] * n)
            self.assertEqual(fallback, n)
            self.assertFalse(prediction.any())

    def test_counting(self):
        before = torch.tensor([True, False, False, True])
        after = torch.tensor([False, True, False, True])
        y = torch.ones(4, dtype=torch.bool)
        row = s.grade((before, after, torch.tensor([1, 2, 13]), 0, 0.0, 0), y)
        out = s.combine([row, row], [0.25, 0.75])
        self.assertEqual((out["full"], out["actual"]), (39, 16))
        self.assertEqual((out["fixed"], out["lost"]), (1, 1))
        self.assertEqual(out["hist"][13], 1)
