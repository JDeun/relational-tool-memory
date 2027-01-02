"""Tiny layer-7 grouped delta-rule oracle, using synthetic weights and tokens."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_ferry_native as ferry
    from rtm_repair_memodaydory_model import Dory, recurrent


@unittest.skipIf(torch is None, "requires torch")
class FerryNative(unittest.TestCase):
    def rand(self, *size):
        return torch.randn(size, generator=self.rng)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(992618)
        n, g, f, d, m, h = 6, 2, 3, 5, 3, 11
        cfg = {
            "hidden_size": h,
            "model_type": "dory2",
            "hidden_act": "relu2",
            "n_input_layers": 8,
            "n_recurrent_layers": 1,
            "n_output_layers": 1,
            "loop_input_mixing": True,
            "layer_types": ["linear_attention"] * 10,
            "rms_norm_eps": 1e-5,
            "linear_num_householder": m,
            "linear_num_value_heads": n,
            "linear_value_head_dim": f,
            "linear_num_key_heads": g,
            "linear_key_head_dim": d,
        }
        path = "model.layers.7.mixer."
        w = {
            "model.layers.7.norm.weight": self.rand(h),
            path + "conv1d.weight": self.rand(m * n * f + m * g * d + g * d, 1, 4) / 2,
            path + "A_log": self.rand(n) / 2 - 2,
            path + "dt_bias": self.rand(n),
            path + "norm.weight": self.rand(n * f),
        }
        for name, size in (
            ("v", m * n * f),
            ("k", m * g * d),
            ("q", g * d),
            ("a", n),
            ("b", m * n),
            ("z", n * f),
            ("out", h),
        ):
            w[path + name + "_proj.weight"] = (
                self.rand(size, n * f if name == "out" else h) / 3
            )
            if name not in ("k", "b"):
                w[path + name + "_proj.bias"] = self.rand(size) / 5
        self.net = Dory(cfg, w)
        self.h = self.rand(3, 13, h)
        self.stops = torch.tensor([0, 4, 2])
        self.ends = torch.tensor([8, 8, 12])
        self.index = torch.tensor([2, 0, 1, 2])
        self.delta = tuple(
            self.rand(4, *tail).double() / 2 for tail in [(d,), (f,), ()]
        )
        self.data = ferry.prepare(self.net, self.h, self.stops, self.ends)

    def test_native_recurrent(self):
        args = []

        def capture(*tensors):
            args.extend(x.double() for x in tensors)
            return recurrent(*args).float()

        self.net.gdp = capture
        self.net.layer(self.h, 7)
        q, k, v, log_g, beta = (a[self.index] for a in args)
        plain = recurrent(q, k, v, log_g, beta)
        ids = torch.arange(len(self.index))
        stops = self.stops[self.index]
        ends = self.ends[self.index]
        for name, value in (
            ("k", k[ids, stops, :, 0]),
            ("v", v[ids, stops, :, 0]),
            ("beta", beta[ids, stops, :, 0]),
            ("log_g", log_g[ids, stops, 0]),
        ):
            torch.testing.assert_close(
                self.data[name][self.index], value, atol=2e-6, rtol=2e-6
            )
        dk, dv, dg = self.delta
        k[ids, stops, 2, 0] += dk
        v[ids, stops, 2, 0] += dv
        log_g[ids, stops, 0] *= dg.exp()
        diff = recurrent(q, k, v, log_g, beta) - plain
        for mode in (True, False):
            now, last = ferry.forward(self.data, self.index, dk, dv, dg, folded=mode)
            torch.testing.assert_close(now, diff[ids, stops, 0], atol=2e-6, rtol=3e-6)
            torch.testing.assert_close(last, diff[ids, ends, 0], atol=2e-6, rtol=3e-6)

    def test_gradients(self):
        small = {k: v for k, v in self.data.items() if k not in ferry.REFERENCE}

        def folded(*args):
            return ferry.forward(small, self.index, *args)

        shifts = [v.requires_grad_() for v in self.delta]
        a = folded(*shifts)
        b = ferry.forward(self.data, self.index, *shifts, folded=False)
        for x, y in zip(a, b, strict=True):
            torch.testing.assert_close(x, y, atol=1e-13, rtol=1e-12)
        seed = self.rand(*a[1].shape).double()
        ga, gb = (torch.autograd.grad(z[1], shifts, seed) for z in (a, b))
        for x, y in zip(ga, gb, strict=True):
            self.assertGreater(float(x.abs().sum()), 1e-10)
            torch.testing.assert_close(x, y, atol=1e-13, rtol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(folded, tuple(shifts), fast_mode=True))

    def test_reset_and_causality(self):
        for mode in (True, False):
            now, last = ferry.forward(self.data, self.index, *self.delta, folded=mode)
            reset, end = ferry.forward(
                self.data, self.index, *self.delta, folded=mode, reset=True
            )
            self.assertTrue(torch.equal(now, reset))
            self.assertGreater(float(last.abs().sum()), 1e-10)
            self.assertEqual(int(end.count_nonzero()), 0)
            zero = [torch.zeros_like(x) for x in self.delta]
            for v in ferry.forward(self.data, self.index, *zero, folded=mode):
                self.assertEqual(int(v.count_nonzero()), 0)
        self.h[:2, 9:] = self.rand(2, 4, 11)
        changed = ferry.prepare(self.net, self.h, self.stops, self.ends)
        for key in ("before", "after", "backward", "end_q"):
            self.assertTrue(torch.equal(self.data[key], changed[key]))

    def test_validation(self):
        for stops, ends in (
            (self.stops - 1, self.ends),
            (self.stops, self.ends - 1),
            (self.stops.float(), self.ends),
            (self.stops, self.ends + 1),
        ):
            with self.assertRaises(ValueError):
                ferry.prepare(self.net, self.h, stops, ends)
        dk, dv, dg = self.delta
        for args in ((dk, dv, dg[:, None]), (dk[:, :1], dv, dg), (dk, dv.float(), dg)):
            with self.assertRaises(ValueError):
                ferry.forward(self.data, self.index, *args)
