"""Independent toy checks of the sparse 6→8 bridge."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_tide_native as tide
    from rtm_repair_memodaydory_model import Dory


@unittest.skipIf(torch is None, "requires torch")
class TideNative(unittest.TestCase):
    def rand(self, *size):
        return torch.randn(size, generator=self.generator)

    def setUp(self):
        self.generator = torch.Generator().manual_seed(991211)
        cfg = {
            "model_type": "dory2",
            "hidden_size": 13,
            "hidden_act": "relu2",
            "n_input_layers": 9,
            "n_recurrent_layers": 1,
            "n_output_layers": 1,
            "layer_types": ["mlp"] * 11,
            "loop_input_mixing": True,
            "rms_norm_eps": 0.17,
        }
        weights = {}
        for layer, width in ((6, 71), (8, 37)):
            p = f"model.layers.{layer}."
            weights[p + "norm.weight"] = self.rand(13)
            weights[p + "mixer.up_proj.weight"] = self.rand(width, 13) / 4
            weights[p + "mixer.up_proj.bias"] = self.rand(width) / 5
            weights[p + "mixer.down_proj.weight"] = self.rand(13, width) / 8
            weights[p + "mixer.down_proj.bias"] = self.rand(13) / 3
        self.net = Dory(cfg, weights)
        self.x = self.rand(10, 13)[::2]
        self.train = self.rand(19, 13)
        self.index = torch.tensor([2, 1, 4, 2])
        self.delta = self.rand(4, 64).double()

    def test_selection(self):
        bank = tide.fit(self.net, self.train)
        self.assertTrue(all(isinstance(v, torch.Tensor) for v in bank.values()))
        x = self.train
        for layer, k in ((6, 64), (8, 32)):
            p = f"model.layers.{layer}."
            z = self.net.linear(
                p + "mixer.up_proj", self.net.norm(x) * self.net.w[p + "norm.weight"]
            )
            down = self.net.w[p + "mixer.down_proj.weight"]
            score = z.std(0, correction=0) * down.norm(dim=0)
            top = sorted(range(len(score)), key=lambda i: -float(score[i]))[:k]
            self.assertEqual(bank[f"rows{layer}"].tolist(), top)
            torch.testing.assert_close(
                bank[f"scale{layer}"], z[:, top].square().mean(0).sqrt()
            )
            if layer == 6:
                a = torch.zeros_like(z)
                a[:, top] = z[:, top].relu().square()
                x = x + self.net.linear(p + "mixer.down_proj", a)

    def test_explicit_and_folded(self):
        for bias in (True, False):
            if not bias:
                self.net.w = {
                    k: v for k, v in self.net.w.items() if not k.endswith(".bias")
                }
            self.check_paths()

    def check_paths(self):
        bank = tide.fit(self.net, self.train)
        data = tide.prepare(self.net, self.x, bank)
        self.assertTrue(all(v.dtype == torch.float64 for v in data.values()))
        small = {k: v for k, v in data.items() if k not in tide.REFERENCE}
        self.assertTrue(all(13 not in v.shape for v in small.values()))
        double = Dory(self.net.c, {k: v.double() for k, v in self.net.w.items()})
        x = self.x.double()[self.index]
        z = double.linear(
            "model.layers.6.mixer.up_proj",
            double.norm(x) * double.w["model.layers.6.norm.weight"],
        )
        rows = bank["rows6"]

        def read(shift):
            a = torch.zeros_like(z)
            a[:, rows] = (z[:, rows] + shift * bank["scale6"]).relu().square()
            y = x + double.linear("model.layers.6.mixer.down_proj", a)
            u = double.linear(
                "model.layers.8.mixer.up_proj",
                double.norm(y) * double.w["model.layers.8.norm.weight"],
            )
            return u[:, bank["rows8"]].relu().square()

        expected = (read(self.delta) - read(0.0)) / bank["scale8"].double().square()
        for folded, source in ((True, small), (False, data)):
            actual = tide.effect(source, self.index, self.delta, folded=folded)
            self.assertEqual(actual.shape, (4, 32))
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
            zero = tide.effect(
                source, self.index, torch.zeros_like(self.delta), folded=folded
            )
            self.assertEqual(zero.count_nonzero().item(), 0)

    def test_gradients(self):
        data = tide.prepare(self.net, self.x, tide.fit(self.net, self.train))
        shift = self.delta.requires_grad_()
        seed = self.rand(4, 32).double()

        def path(delta, folded=True):
            return tide.effect(data, self.index, delta, folded=folded)

        g, h = [
            torch.autograd.grad(path(shift, m), shift, seed)[0] for m in (True, False)
        ]
        self.assertGreater(float(g.abs().sum()), 0)
        torch.testing.assert_close(g, h, rtol=1e-10, atol=1e-10)
        self.assertTrue(torch.autograd.gradcheck(path, (shift,), fast_mode=True))

    def test_ties_and_validation(self):
        self.net.w["model.layers.8.mixer.up_proj.weight"].zero_()
        self.net.w.pop("model.layers.8.mixer.up_proj.bias")
        bank = tide.fit(self.net, self.train[:1])
        self.assertEqual(bank["rows8"].tolist(), list(range(32)))
        torch.testing.assert_close(bank["scale8"], torch.full((32,), 1e-4))
        data = tide.prepare(self.net, self.x, bank)
        for index, delta in (
            (self.index.float(), self.delta),
            (self.index, self.delta.float()),
            (self.index, self.delta[:, :63]),
            (self.index - 2, self.delta),
            (self.index, self.delta * float("nan")),
        ):
            with self.assertRaises(ValueError):
                tide.effect(data, index, delta)
        with self.assertRaises(ValueError):
            tide.prepare(self.net, self.x, {**bank, "rows8": bank["rows8"] * 0})
        with self.assertRaises(ValueError):
            tide.fit(self.net, self.train.double())
