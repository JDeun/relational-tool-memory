"""Compare folded and first-order layer-13 reads to synthetic native Dory."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_ladder_read import read
    from rtm_repair_memodaydory_model import Dory


@unittest.skipIf(torch is None, "requires torch")
class LadderReadTests(unittest.TestCase):
    def setUp(self):
        cfg, weights, *_ = fixture(torch.float32, 989762)
        self.net = Dory(cfg, weights)
        self.rng = torch.Generator().manual_seed(819236)

    def rand(self, *shape):
        return torch.randn(*shape, generator=self.rng, dtype=torch.float32)

    def test_folding_and_finite_differences(self):
        net = self.net
        path = "model.layers.13.mixer."
        for bias in (False, True):
            if bias:
                net.w[path + "up_proj.bias"] = self.rand(13) * 0.2
                net.w[path + "down_proj.bias"] = self.rand(8) * 0.1
            ref = Dory(net.c, {k: v.double() for k, v in net.w.items()})
            for n in (1, 8, 19):
                with self.subTest(bias=bias, n=n):
                    x, step, w = (
                        self.rand(n, 8),
                        self.rand(n, 8) * 0.2,
                        self.rand(8).double(),
                    )
                    with patch.object(net, "linear", wraps=net.linear) as calls:
                        out = read(net, x, step, w)
                    self.assertEqual(
                        [c.args[0] for c in calls.call_args_list], [path + "up_proj"]
                    )
                    for value in out.values():
                        self.assertEqual(value.shape, (n,))
                        self.assertEqual(value.dtype, torch.float64)
                        self.assertEqual(value.device.type, "cpu")
                    native = net.layer((x + step)[:, None], 13)[:, 0].double() @ w
                    torch.testing.assert_close(
                        out["folded"], native, rtol=2e-6, atol=2e-6
                    )
                    self.assertTrue(torch.equal(out["folded"].sign(), native.sign()))

                    def score(t, x=x, step=step, ref=ref, w=w):
                        z = x.double() + t * step.double()
                        return ref.layer(z[:, None], 13)[:, 0] @ w

                    h = 1e-5
                    first = score(0) + (score(h) - score(-h)) / (2 * h)
                    torch.testing.assert_close(
                        out["tangent"], first, rtol=1e-8, atol=1e-8
                    )

    def test_zero_write_zero_state_and_one_active_row(self):
        x, w = self.rand(5, 8), self.rand(8).double()
        x[0].zero_()
        step = torch.zeros_like(x)
        baseline = read(self.net, x, step, w)
        ref = Dory(self.net.c, {k: v.double() for k, v in self.net.w.items()})
        torch.testing.assert_close(
            baseline["tangent"],
            ref.layer(x.double()[:, None], 13)[:, 0] @ w,
            rtol=1e-12,
            atol=1e-12,
        )
        step[0] = self.rand(8)
        edited = read(self.net, x, step, w)
        # At x=0 with no biases the derivative of ReLU-squared is zero.
        torch.testing.assert_close(edited["tangent"][0], step[0].double() @ w)
        for key in baseline:
            self.assertTrue(torch.equal(baseline[key][1:], edited[key][1:]))

    def test_invalid_inputs(self):
        x, w = self.rand(5, 8), self.rand(8).double()
        for args in (
            (x.double(), x, w),
            (x, x[:-1], w),
            (x, x, w.float()),
            (x, x, w[None]),
            (x, x + float("nan"), w),
        ):
            with self.assertRaises(ValueError):
                read(self.net, *args)
        self.net.c["layer_types"][13] = "full_attention"
        with self.assertRaises(ValueError):
            read(self.net, x, x, w)
