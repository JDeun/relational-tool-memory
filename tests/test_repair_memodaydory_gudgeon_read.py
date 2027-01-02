"""Small fabricated GUDGEON states. No Dory checkpoint or experimental text."""

import unittest
from types import SimpleNamespace

try:
    import numpy
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_gudgeon_read as reader
    from rtm_repair_memodaydory_model import Dory, recurrent


class DigitTokenizer:
    def encode(self, text, *, add_special_tokens):
        if add_special_tokens:
            raise AssertionError("No automatic special tokens")
        return SimpleNamespace(ids=list(map(int, text)))


def _toy():
    kinds = ["linear_attention", "mlp", "linear_attention", "mlp", "linear_attention"]
    cfg = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 5,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "layer_types": kinds,
        "rms_norm_eps": 1e-5,
        "linear_num_householder": 1,
        "linear_num_key_heads": 1,
        "linear_key_head_dim": 2,
        "linear_num_value_heads": 1,
        "linear_value_head_dim": 2,
    }
    w = {
        "model.embed_tokens.weight": torch.tensor(
            [[0.5, -0.5], [0.2, 0.3], [1.0, 0.1], [-0.2, 0.7]]
        )
    }
    for j, kind in enumerate(kinds):
        prefix = f"model.layers.{j}."
        w[prefix + "norm.weight"] = torch.tensor([1.0, 0.8])
        p = prefix + "mixer."
        if kind == "mlp":
            w[p + "up_proj.weight"] = torch.eye(2)
            w[p + "down_proj.weight"] = torch.tensor([[0.1, -0.1], [0.25, 0.1]])
            continue
        for name in ("q", "k", "v", "z"):
            w[p + name + "_proj.weight"] = torch.tensor([[0.5, 0.25], [-0.1, 0.5]])
        for name in ("a", "b"):
            w[p + name + "_proj.weight"] = torch.tensor([[0.5, 0.25]])
        w[p + "A_log"] = torch.zeros(1)
        w[p + "dt_bias"] = torch.zeros(1)
        w[p + "conv1d.weight"] = torch.tensor([0.25, 0.75]).repeat(6, 1, 1)
        w[p + "norm.weight"] = torch.tensor([1.2, 0.7])
        w[p + "out_proj.weight"] = torch.tensor([[0.8, -0.5], [0.7, 0.3]])
    return Dory(cfg, w, recurrent)


@unittest.skipIf(torch is None, "requires torch and numpy")
class GudgeonRead(unittest.TestCase):
    def test_bos_and_padding_by_length(self):
        ids, mask, cost = reader._tokens(DigitTokenizer(), ["203", "1"])
        self.assertEqual(ids.tolist(), [[1, 2, 0, 3], [1, 1, 0, 0]])
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(
            mask.tolist(), [[False, True, True, True], [False, True, False, False]]
        )
        self.assertEqual(cost.tolist(), [[4, 4], [2, 4]])
        for invalid in ("", "  ", ["1", "2"]):
            with self.assertRaises(ValueError):
                reader._tokens(DigitTokenizer(), [invalid])

    def test_prefix_right_padding_and_native_levels(self):
        net = _toy()
        tokens, _, _ = reader._tokens(DigitTokenizer(), ["203", "1"])
        block = torch.empty(4, 2, 4, 2)
        reader._prefix(net, tokens, block)
        for i, length in enumerate([4, 2]):
            x = net.w["model.embed_tokens.weight"][tokens[i : i + 1, :length]]
            states = [x]
            for j in range(5):
                x = net.layer(x, j)
                if j in (0, 2, 4):
                    states.append(x)
            torch.testing.assert_close(block[:, i, :length], torch.cat(states))
        self.assertEqual(block.numpy().dtype, numpy.float32)

    def test_two_projection_orders(self):
        net = _toy()
        tokens, _, _ = reader._tokens(DigitTokenizer(), ["203", "2"])
        x = net.layer(net.w["model.embed_tokens.weight"][tokens], 0)
        weight = torch.tensor(
            [
                [[0.0, 0.1, 0.2, 0.7], [0.0, 1 / 3, 1 / 3, 1 / 3]],
                [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            ]
        )
        for biased in (False, True):
            if biased:
                net.w["model.layers.2.mixer.out_proj.bias"] = torch.tensor([0.2, -0.3])
                # A non-unit test row checks the total bias mass explicitly.
                weight[0, 0] *= 2
            ref = torch.bmm(weight, net.layer(net.layer(x, 1), 2))
            full, fold = reader.suffix(net, x, weight)
            self.assertEqual(tuple(full.shape), (2, 2, 2))
            torch.testing.assert_close(full, ref, rtol=0, atol=0)
            torch.testing.assert_close(fold, ref, rtol=1e-5, atol=1e-6)
        with self.assertRaises(ValueError):
            reader.suffix(net, x, weight[:, 0])
