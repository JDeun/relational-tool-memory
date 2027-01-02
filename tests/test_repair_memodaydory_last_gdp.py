"""Toy causal linear-attention replay checks against both full Dory backends."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_last_gdp import cache, replay
    from rtm_repair_memodaydory_model import Dory, parallel, recurrent
    from test_repair_memodaydory_compact import toy


PATH = "model.layers.6.mixer."


def inputs(dtype, width=4):
    cfg, weights, _ = toy(dtype)
    kernel = PATH + "conv1d.weight"
    weights[kernel] = weights[kernel][:, :, :width]
    cfg["linear_conv_kernel_dim"] = width
    # A bias on Q distinguishes actual left padding from projecting zero tokens.
    for tag in "vkqabz":
        name = PATH + tag + "_proj."
        size = len(weights[name + "weight"])
        weights[name + "bias"] = torch.linspace(-0.1, 0.1, size, dtype=dtype)
    rng = torch.Generator().manual_seed(673)
    last = torch.tensor([8, 0, 2, 5, 1, 9])
    x = torch.randn(len(last), 10, 8, generator=rng, dtype=dtype)
    x[torch.arange(x.size(1)) > last[:, None]] = 0
    endpoint = torch.randn(len(last), 1, 8, generator=rng, dtype=dtype)
    return Dory(cfg, weights), x, last, endpoint


def reference(net, x, last, endpoint, backend):
    full = Dory(net.c, net.w, backend)
    rows = torch.arange(len(x))
    modified = x.clone()
    modified[rows, last] = endpoint[:, 0]
    return full.mix(modified, PATH, "linear_attention")[rows, last][:, None]


@unittest.skipIf(torch is None, "requires torch")
class LastGDP(unittest.TestCase):
    def test_repeated_endpoint_edits_and_restore(self):
        for dtype, tol in ((torch.float32, 2e-5), (torch.float64, 1e-12)):
            for width in (1, 2, 4):
                net, x, last, endpoint = inputs(dtype, width)
                rows = torch.arange(len(x))
                original = x[rows, last][:, None]
                before = x.clone(), last.clone(), endpoint.clone()
                with (
                    self.subTest(dtype=dtype, width=width),
                    patch.object(net, "mix", side_effect=AssertionError),
                    patch.object(net, "gdp", side_effect=AssertionError),
                ):
                    saved = cache(net, x, PATH, last)
                    self.assertEqual(saved[0].shape, (len(x), 4, 3, 2))
                    self.assertEqual(saved[1].shape, (len(x), width - 1, 48))
                    snapshot = tuple(t.clone() for t in saved)
                    initial = replay(net, original, PATH, saved)
                    for new in (original, endpoint, -endpoint):
                        result = replay(net, new, PATH, saved)
                        self.assertEqual(result.shape, new.shape)
                        for backend in (recurrent, parallel):
                            expected = reference(net, x, last, new, backend)
                            torch.testing.assert_close(
                                result, expected, rtol=tol, atol=tol
                            )
                    self.assertTrue(
                        torch.equal(initial, replay(net, original, PATH, saved))
                    )
                    torch.testing.assert_close(saved, snapshot, rtol=0, atol=0)
                    torch.testing.assert_close(
                        (x, last, endpoint), before, rtol=0, atol=0
                    )

    def test_history_and_state_ignore_old_endpoints_and_right_padding(self):
        net, x, last, endpoint = inputs(torch.float64)
        state, history = cache(net, x.requires_grad_(), PATH, last)
        for tensor in (state, history):
            self.assertFalse(tensor.requires_grad)
            self.assertIsNone(tensor._base)
            self.assertEqual(
                tensor.untyped_storage().nbytes(),
                tensor.numel() * tensor.element_size(),
            )
        packed = torch.cat([net.linear(PATH + tag + "_proj", x) for tag in "vkq"], -1)
        expected = torch.zeros_like(history)
        for i, t in enumerate(last.tolist()):
            count = min(t, 3)
            expected[i, 3 - count :] = packed[i, t - count : t]
        torch.testing.assert_close(history, expected, rtol=1e-12, atol=1e-12)
        self.assertFalse(state[last == 0].any())
        stale = x.detach().clone()
        stale[torch.arange(x.size(1)) >= last[:, None]] = torch.nan
        clean = cache(net, stale, PATH, last)
        torch.testing.assert_close(clean, (state, history), atol=0, rtol=0)
        out = replay(net, endpoint, PATH, clean)
        torch.testing.assert_close(
            out, reference(net, x, last, endpoint, recurrent), atol=1e-12, rtol=1e-12
        )

    def test_all_first_tokens_have_empty_prefix(self):
        for width in (1, 4):
            net, x, last, endpoint = inputs(torch.float32, width)
            last.zero_()
            with patch.object(net, "linear", side_effect=AssertionError):
                saved = cache(net, x[:, :1], PATH, last)
            self.assertFalse(any(t.any() for t in saved))
            out = replay(net, endpoint, PATH, saved)
            torch.testing.assert_close(
                out, net.mix(endpoint, PATH, "linear_attention"), rtol=2e-5, atol=2e-5
            )

    def test_changed_older_prefix_requires_fresh_state(self):
        net, x, last, endpoint = inputs(torch.float64)
        saved = cache(net, x, PATH, last)
        changed = x.clone()
        changed[0, 2] *= -3
        updated = cache(net, changed, PATH, last)
        self.assertTrue(torch.equal(saved[1], updated[1]))
        self.assertFalse(torch.equal(saved[0][0], updated[0][0]))
        stale = replay(net, endpoint, PATH, saved)
        fresh = replay(net, endpoint, PATH, updated)
        expected = reference(net, changed, last, endpoint, parallel)
        self.assertFalse(torch.allclose(stale[0], expected[0], atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.equal(stale[1:], fresh[1:]))
        torch.testing.assert_close(fresh, expected, atol=1e-12, rtol=1e-12)

    def test_input_and_cache_validation(self):
        net, x, last, endpoint = inputs(torch.float32)
        for bad in (last.int(), last[:, None], last - 1, last + 1, last.to("meta")):
            with self.assertRaises(ValueError):
                cache(net, x, PATH, bad)
        for bad in (x.double(), x[:, :, :-1], x[0], x.to("meta")):
            with self.assertRaises(ValueError):
                cache(net, bad, PATH, last)
        state, history = cache(net, x, PATH, last)
        for bad in (
            None,
            (state,),
            (state[:, :-1], history),
            (state, history[:, :-1]),
            (state, history.double()),
        ):
            with self.assertRaises(ValueError):
                replay(net, endpoint, PATH, bad)
        with self.assertRaises(ValueError):
            replay(net, x, PATH, (state, history))
