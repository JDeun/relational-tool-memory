"""Tap-wise convolution parity on small CPU tensors and a synthetic prefill."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_head_conv as conv
    from rtm_repair_memodaydory_compact import Compact
    from rtm_repair_memodaydory_lean_model import LeanMixin
    from test_repair_memodaydory_compact import toy
    from test_repair_memodaydory_isolate_model import batch

    class Lean(LeanMixin, Compact):
        pass

    class Tapped(conv.TapMixin, Compact):
        pass


def close(actual, expected, dtype):
    tol = 2e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


@unittest.skipIf(torch is None, "requires torch")
class TestHeadConv(unittest.TestCase):
    def test_strides_no_unfold_and_owned_output(self):
        rng = torch.Generator().manual_seed(591)
        for dtype in (torch.float32, torch.float64):
            for width in range(1, 6):
                for batch_size, time, channels in ((1, 1, 1), (3, 7, 17), (2, 2, 9)):
                    data = torch.randn(
                        batch_size,
                        channels,
                        2 * (time + width - 1),
                        dtype=dtype,
                        generator=rng,
                    )
                    weights = torch.randn(
                        channels, 2 * width, dtype=dtype, generator=rng
                    )
                    x, k = data.transpose(1, 2)[:, 1::2], weights[:, ::2]
                    before, saved = x.clone(), k.clone()
                    expected = (x.unfold(1, width, 1) * k).sum(-1)
                    with patch.object(
                        torch.Tensor, "unfold", side_effect=AssertionError
                    ):
                        y = conv.convolve(x, k)
                    self.assertEqual(y.shape, (batch_size, time, channels))
                    self.assertEqual(y.dtype, dtype)
                    self.assertTrue(y.is_contiguous())
                    close(y, expected, dtype)
                    y.zero_()
                    self.assertTrue(torch.equal(x, before))
                    self.assertTrue(torch.equal(k, saved))

    def test_round_product_separately(self):
        # The second product rounds to one. Fused multiply-add would keep
        # the negative residual -d*d instead of cancelling the first tap.
        for dtype, d in ((torch.float32, 2**-13), (torch.float64, 2**-27)):
            x = torch.tensor([[[-1.0], [1.0 + d]]], dtype=dtype)
            k = torch.tensor([[1.0, 1.0 - d]], dtype=dtype)
            self.assertEqual(conv.convolve(x, k).item(), 0.0)

    def test_projection_padding_and_views(self):
        ids, marks = batch()
        path = "model.layers.0.mixer."
        sizes = (24, 18, 6)
        for dtype in (torch.float32, torch.float64):
            cfg, weights, _ = toy(dtype)
            old = Lean(cfg, weights)
            new = Tapped(cfg, weights)
            for net in (old, new):
                short = net.prepare(ids, marks)
            x = weights["model.embed_tokens.weight"][short]
            saved = x.clone()
            with torch.no_grad():
                reference = old._lean_convolution(x, path, sizes)
                with patch.object(conv, "convolve", wraps=conv.convolve) as called:
                    actual = new._lean_convolution(x, path, sizes)
                padded, kernel = called.call_args.args
                self.assertEqual(kernel.shape, (sum(sizes), 4))
                self.assertFalse(padded[:, :3].any())
                valid = torch.arange(short.shape[1]) <= marks[:, :1]
                self.assertFalse(padded[:, 3:][~valid].any())
                for tag, projection in zip(
                    "vkq", padded[:, 3:].split(sizes, -1), strict=True
                ):
                    dense = x[valid] @ weights[path + tag + "_proj.weight"].T
                    close(projection[valid], dense, dtype)
                close(actual, reference, dtype)
                self.assertLess(new.n_unique, new.n_valid)
                self.assertLess(new.n_valid, new.n_trimmed)
                for value in actual:
                    self.assertEqual(
                        value.untyped_storage().data_ptr(),
                        actual[0].untyped_storage().data_ptr(),
                    )
                self.assertEqual([v.storage_offset() for v in actual], [0, 24, 42])
                actual[0].fill_(1)
                close(actual[1:], reference[1:], dtype)
                self.assertTrue(torch.equal(saved, x))

    def test_full_toy_prefill(self):
        ids, marks = batch()
        for dtype in (torch.float32, torch.float64):
            for width in range(1, 6):
                cfg, weights, _ = toy(dtype)
                cfg["linear_conv_kernel_dim"] = width
                for key, weight in weights.items():
                    if key.endswith("conv1d.weight"):
                        weights[key] = torch.cat((weight, weight[:, :, :1]), -1)[
                            :, :, :width
                        ]

                def forward(net):
                    encoded = net.encode(net.prepare(ids, marks))
                    return encoded, net.finish(encoded, 1)

                expected = forward(Lean(cfg, weights))
                with patch.object(conv, "convolve", wraps=conv.convolve) as called:
                    actual = forward(Tapped(cfg, weights))
                    self.assertEqual(called.call_count, 3)
                close(actual, expected, dtype)

    def test_invalid_inputs(self):
        x = torch.ones(2, 4, 3)
        w = torch.ones(3, 2)
        for padded, kernel in (
            (None, w),
            (x, None),
            (x[0], w),
            (x, w[:, 0]),
            (x.double(), w),
            (x.half(), w.half()),
            (x, w[:2]),
            (x, torch.ones(3, 5)),
            (x[:0], w),
            (x, w[:, :0]),
            (x.to_sparse(), w),
            (x, w.to_sparse()),
            (x[:1].expand(2, -1, -1), w),
            (x, w.as_strided((3, 2), (1, 1))),
            (x, torch.empty((3, 2), device="meta")),
        ):
            with self.assertRaises(ValueError):
                conv.convolve(padded, kernel)
