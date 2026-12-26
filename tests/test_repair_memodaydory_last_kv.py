"""Synthetic Dory attention with changed final tokens and unequal prefixes."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_last_kv import cache, replay
    from rtm_repair_memodaydory_model import Dory


PATH = "model.layers.0.mixer."


def example(dtype, kv=2, bias=True):
    config = {
        "model_type": "dory2",
        "hidden_act": "relu2",
        "loop_input_mixing": True,
        "n_input_layers": 1,
        "n_recurrent_layers": 0,
        "n_output_layers": 0,
        "layer_types": ["full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": kv,
        "head_dim": 5,
        "rms_norm_eps": 1e-6,
    }
    generator = torch.Generator().manual_seed(1687)

    def rand(*shape):
        return torch.randn(*shape, dtype=dtype, generator=generator)

    weights = {}
    for tag, out, inp in (
        ("q", 20, 13),
        ("k", 5 * kv, 13),
        ("v", 5 * kv, 13),
        ("o", 13, 20),
    ):
        key = PATH + tag + "_proj"
        weights[key + ".weight"] = rand(out, inp) / inp**0.5
        if bias:
            weights[key + ".bias"] = rand(out) / 4
    return (
        Dory(config, weights),
        rand(4, 13, 7).transpose(1, 2),
        torch.tensor([0, 4, 2, 6]),
        rand(4, 1, 13),
    )


@unittest.skipIf(torch is None, "requires torch")
class LastKV(unittest.TestCase):
    def test_changed_endpoints_match_full_attention(self):
        for dtype in (torch.float32, torch.float64):
            for kv, bias in ((1, False), (2, True), (4, True)):
                net, x, last, endpoint = example(dtype, kv, bias)
                rows = torch.arange(len(x))
                for positions in (
                    last,
                    torch.zeros_like(last),
                    torch.full_like(last, 3),
                ):
                    saved = cache(net, x, PATH, positions)
                    before = tuple(t.clone() for t in saved)
                    for replacement in (
                        endpoint,
                        -endpoint,
                        x[rows, positions][:, None],
                    ):
                        with self.subTest(
                            dtype=dtype, kv=kv, positions=positions.tolist()
                        ):
                            updated = x.clone()
                            updated[rows, positions] = replacement[:, 0]
                            ref = net.mix(updated, PATH, "full_attention")[
                                rows, positions
                            ][:, None]
                            got = replay(net, replacement, PATH, saved)
                            tol = 3e-6 if dtype == torch.float32 else 1e-12
                            torch.testing.assert_close(got, ref, rtol=tol, atol=tol)
                    for old, current in zip(before, saved, strict=True):
                        self.assertTrue(torch.equal(old, current))

    def test_only_valid_prefix_projected_and_retained(self):
        net, x, last, endpoint = example(torch.float64)
        x.requires_grad_()
        original = x.detach().clone()
        with patch.object(net, "linear", wraps=net.linear) as linear:
            saved = cache(net, x, PATH, last)
        self.assertEqual(
            [c.args[0] for c in linear.call_args_list],
            [PATH + "k_proj", PATH + "v_proj"],
        )
        self.assertTrue(all(c.args[1].shape == (12, 13) for c in linear.call_args_list))
        self.assertTrue(torch.equal(original, x))
        self.assertNotEqual(last.data_ptr(), saved[2].data_ptr())
        for value in saved[:2]:
            self.assertEqual(value.shape, (4, 2, 6, 5))
            self.assertFalse(value.requires_grad)
            self.assertEqual(
                value.untyped_storage().nbytes(), value.numel() * value.element_size()
            )
            for i, stop in enumerate(last.tolist()):
                self.assertFalse(value[i, :, stop:].any())
        poisoned = original.clone()
        for i, stop in enumerate(last.tolist()):
            poisoned[i, stop:] = torch.nan
        again = cache(net, poisoned, PATH, last)
        for left, right in zip(saved, again, strict=True):
            self.assertTrue(torch.equal(left, right))
        expected = replay(net, endpoint, PATH, saved)
        original.fill_(float("nan"))
        x.detach().zero_()
        last.zero_()
        self.assertTrue(torch.equal(expected, replay(net, endpoint, PATH, saved)))

    def test_corruption_and_bad_shapes(self):
        net, x, last, endpoint = example(torch.float32)
        k, v, positions = cache(net, x, PATH, last)
        badkey = k.clone()
        badkey[1, 0, 0, 0] = torch.nan
        badvalue = v.clone()
        badvalue[0, 0, 0, 0] = 1
        for bad in (
            None,
            (k, v),
            [k, v, last],
            (badkey, v, last),
            (k, badvalue, last),
            (k.double(), v, last),
            (k[:, :1], v, last),
            (k, v[:, :, :-1], last),
            (k, v, positions + 1),
            (k, v, positions - 1),
            (k, v, last.int()),
            (k.to_sparse(), v, last),
            (k, None, last),
        ):
            with self.assertRaises(ValueError):
                replay(net, endpoint, PATH, bad)
        for value in (
            endpoint.double(),
            endpoint[:3],
            x,
            endpoint * torch.inf,
            endpoint.to_sparse(),
        ):
            with self.assertRaises(ValueError):
                replay(net, value, PATH, (k, v, last))
        self.assertTrue(torch.isfinite(replay(net, endpoint, PATH, (k, v, last))).all())

    def test_bad_inputs_and_head_configuration(self):
        net, x, last, _ = example(torch.float32)
        for positions in (
            None,
            last - 1,
            last + 1,
            last.int(),
            last[:, None],
            last[:2],
            last.to_sparse(),
        ):
            with self.assertRaises(ValueError):
                cache(net, x, PATH, positions)
        for value in (
            None,
            x[:0],
            x.half(),
            x.double(),
            x * torch.nan,
            x.to_sparse(),
            x[:, :, :-1],
        ):
            with self.assertRaises(ValueError):
                cache(net, value, PATH, last)
        with self.assertRaises(ValueError):
            cache(net, x, "missing.", last)
        for invalid in (0, 3, True):
            net.c["num_key_value_heads"] = invalid
            with self.assertRaises(ValueError):
                cache(net, x, PATH, last)
