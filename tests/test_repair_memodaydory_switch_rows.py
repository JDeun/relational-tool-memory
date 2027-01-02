"""Toy-only checks for class-specific sparse MLP6 and intervention arithmetic."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_switch_rows import apply, fit


@unittest.skipIf(torch is None, "requires torch")
class SwitchRows(unittest.TestCase):
    def setUp(self):
        cfg, w, *_ = fixture(torch.float32, 990715)
        self.net = Dory(cfg, w)
        self.rng = torch.Generator().manual_seed(990716)
        self.path = "model.layers.6."
        self.up = self.path + "mixer.up_proj"
        self.down = self.path + "mixer.down_proj"
        self.inner = w[self.up + ".weight"].shape[0]
        self.train = self.rand((7, 6, 2, 2, 8))
        self.labels = torch.tensor(
            [[[0, 0], [0, 1], [0, 1], [1, 0], [1, 1], [1, 1]]] * 7, dtype=torch.bool
        )
        self.states = self.rand((10, 3, 8))[::2]
        self.choice = torch.tensor([1, 0, 1, 2, 0])
        self.signal = self.rand((5, 3, 2))

    def rand(self, shape):
        return torch.randn(shape, generator=self.rng)

    def biases(self):
        for path in (self.up, self.down):
            self.net.w[path + ".bias"] = (
                self.rand((self.net.w[path + ".weight"].shape[0],)) * 0.05
            )

    def pre(self, x):
        return self.net.linear(
            self.up, self.net.norm(x) * self.net.w[self.path + "norm.weight"]
        )

    def test_class_statistics(self):
        self.biases()
        # Use different success counts per tool so omitting the within-language
        # centering would change the contrasts.
        self.labels[:3, 0, :] = True
        self.labels[-1, 4:, :] = False
        bank = fit(self.net, self.train, self.labels, k=3)
        z = self.pre(self.train).double()
        values = torch.stack([z, z.relu().square()], dim=-2)
        columns = self.net.w[self.down + ".weight"].double().square().sum(0).sqrt()
        for group in range(3):
            rows = [[], []]
            for t in range(7):
                for lang in range(2):
                    obs = values[t, :, lang]
                    mean = obs.reshape(12, 2, -1).mean(0)
                    for c in range(6):
                        y = self.labels[t, c].int().tolist()
                        if group == 2 or (y[0] ^ y[1]) == group:
                            for s in range(2):
                                rows[y[s]].append(obs[c, s] - mean)
            gap = (torch.stack(rows[1]).mean(0) - torch.stack(rows[0]).mean(0)) / 2
            if group < 2:
                torch.testing.assert_close(
                    bank["template"][group], gap[0].float(), rtol=2e-5, atol=1e-6
                )
            score = gap[1].abs() * columns
            top = sorted(range(self.inner), key=lambda j: -float(score[j]))[:3]
            self.assertEqual(bank["indices"][group].tolist(), top)

    def test_empty_classes_and_deterministic_ties(self):
        labels = torch.zeros_like(self.labels)
        bank = fit(self.net, self.train, labels, k=4)
        self.assertFalse(bank["template"].any())
        self.assertEqual(bank["indices"].tolist(), [list(range(4))] * 3)
        bank = fit(self.net, self.train, self.labels[:, :, :1].expand(-1, -1, 2), k=4)
        self.assertFalse(bank["template"][1].any())
        self.assertEqual(bank["indices"][1].tolist(), list(range(4)))
        self.assertTrue(torch.equal(bank["indices"][0], bank["indices"][2]))

    def test_full_no_write_equals_native(self):
        self.biases()
        bank = fit(self.net, self.train, self.labels, self.inner)
        result = apply(self.net, self.states, bank, self.choice, self.signal * 0)
        torch.testing.assert_close(
            result["h6"], self.net.layer(self.states, 6), atol=1e-6, rtol=2e-6
        )
        self.assertFalse(result["delta"].any())

    def test_dense_reference_and_tangent(self):
        self.biases()
        bank = fit(self.net, self.train, self.labels, k=4)
        pre = self.pre(self.states)
        delta = self.signal @ bank["template"]
        idx = bank["indices"][self.choice][:, None, :].expand(-1, 3, -1)
        keep = torch.zeros_like(pre).scatter_(2, idx, 1.0)
        for tangent in (False, True):
            out = apply(
                self.net, self.states, bank, self.choice, self.signal, tangent=tangent
            )
            post = (
                pre.relu().square() + 2 * pre.relu() * delta
                if tangent
                else (pre + delta).relu().square()
            )
            expected = self.states + self.net.linear(self.down, post * keep)
            torch.testing.assert_close(out["h6"], expected, rtol=2e-6, atol=2e-6)
            torch.testing.assert_close(out["pre"], pre.gather(2, idx))
            torch.testing.assert_close(out["delta"], delta.gather(2, idx))

    def test_actual_omissions(self):
        self.biases()
        bank = fit(self.net, self.train, self.labels, k=2)
        choice = torch.ones_like(self.choice)
        good = apply(self.net, self.states, bank, choice, self.signal)
        skip = torch.ones(self.inner, dtype=torch.bool)
        skip[bank["indices"][1]] = False
        self.net.w[self.up + ".weight"][skip] = float("nan")
        self.net.w[self.up + ".bias"][skip] = float("nan")
        self.net.w[self.down + ".weight"][:, skip] = float("nan")
        linear = torch.nn.functional.linear
        with patch("torch.nn.functional.linear", wraps=linear) as operations:
            alternate = apply(self.net, self.states, bank, choice, self.signal)
        self.assertEqual(
            [tuple(c.args[1].shape) for c in operations.call_args_list],
            [(2, 8), (8, 2)],
        )
        for name, value in good.items():
            self.assertTrue(torch.equal(value, alternate[name]))
        self.net.w[self.up + ".weight"][:] = float("nan")
        with self.assertRaises(ValueError):
            apply(self.net, self.states, bank, choice, self.signal)

    def test_reject_fit(self):
        for k in (True, 0, -1, self.inner + 1, 2.0):
            with self.assertRaises(ValueError):
                fit(self.net, self.train, self.labels, k)
        for x, y in (
            (self.train.double(), self.labels),
            (self.train[:6], self.labels),
            (self.train, self.labels.int()),
            (self.train, self.labels[:6]),
            (self.train * float("inf"), self.labels),
        ):
            with self.assertRaises(ValueError):
                fit(self.net, x, y, k=2)
        with (
            patch.dict(self.net.c, {"n_input_layers": 6}),
            self.assertRaises(ValueError),
        ):
            fit(self.net, self.train, self.labels, k=2)

    def test_reject_apply(self):
        b = fit(self.net, self.train, self.labels, k=3)
        x, c, s = self.states, self.choice, self.signal
        for args in (
            (x[:0], b, c, s),
            (x, b, c + 1, s),
            (x, b, c.int(), s),
            (x, b, c, s[:4]),
            (x, b, c, s * float("nan")),
            (x, {**b, "template": b["template"].double()}, c, s),
            (x, {**b, "indices": b["indices"] * 0}, c, s),
            (x, {**b, "indices": b["indices"] - self.inner}, c, s),
        ):
            with self.assertRaises(ValueError):
                apply(self.net, *args)
        with torch.autocast("cpu"), self.assertRaises(ValueError):
            apply(self.net, x, b, c, s)
        with self.assertRaises(ValueError):
            apply(self.net, x, b, c, s, tangent=1)
