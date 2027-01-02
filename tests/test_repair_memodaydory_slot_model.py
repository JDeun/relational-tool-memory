"""Synthetic Dory checks with explicit native sequences as attention references."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_slot_model import forward


@unittest.skipIf(torch is None, "requires torch")
class SlotTests(unittest.TestCase):
    def inputs(self, dtype):
        cfg, w, *_ = fixture(dtype, 989123)
        rng = torch.Generator().manual_seed(383)
        rows = torch.randn(8, 3, cfg["hidden_size"], dtype=dtype, generator=rng)
        return Dory(cfg, w), rows[:, 2], rows[:, :2]

    def test_native_sequences(self):
        # q=1/2 weights the three keys 3:1:2, reproduced by literal repetitions.
        for dtype in (torch.float32, torch.float64):
            net, x, history = self.inputs(dtype)
            for signal, counts in (
                (0, (1, 1, 1)),
                (1, (2, 0, 1)),
                (-1, (0, 2, 1)),
                (0.5, (3, 1, 2)),
            ):
                with self.subTest(dtype=dtype, signal=signal):
                    q = torch.full((8,), signal, dtype=dtype)
                    rows = torch.cat((history, x[:, None]), dim=1)
                    explicit = rows.repeat_interleave(torch.tensor(counts), dim=1)
                    native = net.layer(explicit, 12)
                    targets = (native[:, -1], net.layer(native, 13)[:, -1])
                    for actual, expected in zip(
                        forward(net, x, history, q), targets, strict=True
                    ):
                        self.assertEqual(actual.shape, x.shape)
                        self.assertEqual(actual.dtype, dtype)
                        tol = 2e-6 if dtype == torch.float32 else 1e-12
                        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

    def test_swapping_masking_and_isolation(self):
        net, x, history = self.inputs(torch.float64)
        q = torch.tensor([1, -1, 0.2, 0, -0.6, 0.1, 0.8, -0.1], dtype=x.dtype)
        baseline = forward(net, x, history, q)
        swapped = forward(net, x, history.flip(1), -q)
        changed = history.clone()
        changed[0, 1].neg_()
        changed[1, 0].neg_()
        changed[2].neg_()
        perturbed = forward(net, x, changed, q)
        for a, b, c in zip(baseline, swapped, perturbed, strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
            self.assertTrue(torch.equal(a[:2], c[:2]))
            self.assertFalse(torch.equal(a[2], c[2]))
            self.assertTrue(torch.equal(a[3:], c[3:]))

    def test_reject_invalid(self):
        net, x, history = self.inputs(torch.float32)
        q = torch.zeros(8)
        for args in (
            (x[1:], history, q),
            (x, history[:, :1], q),
            (x, history, q[:, None]),
            (x, history, q + 1.01),
            (x, history, q + float("nan")),
            (x, history.double(), q),
        ):
            with self.assertRaises(ValueError):
                forward(net, *args)
