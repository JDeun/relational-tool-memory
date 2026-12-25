"""Verify sparse arithmetic and gradients using toy tensors only."""

import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_duet_native import fit, folded, forward, prepare
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory


@unittest.skipIf(torch is None, "requires torch")
class Native(unittest.TestCase):
    def setUp(self):
        cfg, w, *_ = fixture(torch.float32, 990902)
        self.net = Dory(cfg, w)
        self.prefix = "model.layers.6."
        self.up = self.prefix + "mixer.up_proj"
        self.down = self.prefix + "mixer.down_proj"
        self.inner = len(w[self.up + ".weight"])
        self.rng = torch.Generator().manual_seed(990903)
        self.x = self.rand(10, 8)[::2]
        self.train = self.rand(17, 8)
        self.w = self.rand(8)

    def rand(self, *shape):
        return torch.randn(shape, generator=self.rng)

    def biases(self):
        self.net.w[self.up + ".bias"] = self.rand(self.inner)
        self.net.w[self.down + ".bias"] = self.rand(8)

    def pre(self, x):
        return self.net.linear(
            self.up, self.net.norm(x) * self.net.w[self.prefix + "norm.weight"]
        )

    def test_row_rank_and_scale(self):
        self.biases()
        bank = fit(self.net, self.train, 4)
        z = self.pre(self.train).double()
        sd = (z - z.mean(0)).square().mean(0).sqrt()
        norm = self.net.w[self.down + ".weight"].double().square().sum(0).sqrt()
        top = sorted(range(self.inner), key=lambda j: -float(sd[j] * norm[j]))[:4]
        self.assertEqual(bank["rows"].tolist(), top)
        torch.testing.assert_close(
            bank["scale"], z[:, top].square().mean(0).sqrt().float()
        )

    def test_population_ties_and_floor(self):
        self.net.w[self.up + ".weight"].zero_()
        bank = fit(self.net, self.train[:1], 3)
        self.assertEqual(bank["rows"].tolist(), [0, 1, 2])
        torch.testing.assert_close(bank["scale"], torch.full((3,), 1e-4))
        self.net.w[self.up + ".bias"] = torch.arange(self.inner, dtype=torch.float32)
        bank = fit(self.net, self.train[:1], 3)
        self.assertEqual(bank["rows"].tolist(), [0, 1, 2])
        torch.testing.assert_close(bank["scale"], torch.tensor([1e-4, 1, 2]))

    def test_dense_equivalence(self):
        for use_bias in (False, True):
            if use_bias:
                self.biases()
            bank = fit(self.net, self.train, self.inner)
            data = prepare(self.net, self.x, bank)
            result = forward(data, torch.zeros_like(data["z"]), self.w)
            expected = self.net.layer(self.x[:, None, :], 6)[:, 0]
            torch.testing.assert_close(result["after"], expected)
            for key in ("score", "plain", "folded", "tangent"):
                torch.testing.assert_close(result[key], expected @ self.w)

    def test_direction_controls(self):
        self.biases()
        bank = fit(self.net, self.train, 4)
        data = prepare(self.net, self.x, bank)
        rows = bank["rows"]
        self.assertIs(data["x"], self.x)
        z = self.pre(self.x)
        torch.testing.assert_close(data["z"], z[:, rows])
        shift = self.rand(len(self.x), 4) * 3
        step = torch.zeros_like(z)
        step[:, rows] = shift * bank["scale"]
        mask = torch.zeros(self.inner)
        mask[rows] = 1
        result = forward(data, shift, self.w)
        for key, post in (
            ("score", (z + step).relu().square()),
            ("plain", z.relu().square()),
            ("tangent", z.relu().square() + 2 * z.relu() * step),
        ):
            expected = self.x + self.net.linear(self.down, mask * post)
            torch.testing.assert_close(
                result[key], expected @ self.w, atol=1e-5, rtol=2e-5
            )
            if key == "score":
                torch.testing.assert_close(result["after"], expected)
        torch.testing.assert_close(
            result["folded"], result["score"], atol=1e-5, rtol=2e-5
        )
        self.assertFalse(torch.equal(result["tangent"], result["score"]))
        self.assertTrue(torch.equal(result["folded"], folded(data, shift, self.w)))

    def test_gradients_and_contraction(self):
        self.biases()
        raw = prepare(self.net, self.x, fit(self.net, self.train, 4))
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
            data = {k: v.to(dtype) for k, v in raw.items()}
            d = self.rand(5, 4).to(dtype).requires_grad_()
            w = self.w.to(dtype).requires_grad_()
            with patch("torch.nn.functional.linear", side_effect=AssertionError):
                scores = folded(data, d, w)
            other = forward(data, d, w)["score"]
            torch.testing.assert_close(scores, other, atol=tol, rtol=tol)
            seed = self.rand(5).to(dtype)
            expected = torch.autograd.grad(other, (d, w), grad_outputs=seed)
            actual = torch.autograd.grad(scores, (d, w), grad_outputs=seed)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=tol, rtol=tol)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda u, v: folded(data, u, v), (d, w), fast_mode=True
            )
        )

    def test_sparse_access(self):
        self.biases()
        bank = fit(self.net, self.train, 2)
        original = prepare(self.net, self.x, bank)
        omitted = torch.ones(self.inner, dtype=torch.bool)
        omitted[bank["rows"]] = False
        self.net.w[self.up + ".weight"][omitted] = float("nan")
        self.net.w[self.up + ".bias"][omitted] = float("nan")
        self.net.w[self.down + ".weight"][:, omitted] = float("nan")
        with patch(
            "torch.nn.functional.linear", wraps=torch.nn.functional.linear
        ) as ops:
            restored = prepare(self.net, self.x, bank)
            forward(restored, torch.zeros_like(restored["z"]), self.w)
        self.assertEqual(
            [tuple(a.args[1].shape) for a in ops.call_args_list], [(2, 8), (8, 2)]
        )
        for key in original:
            self.assertTrue(torch.equal(original[key], restored[key]))

    def test_validation(self):
        for k in (0, True, self.inner + 1, 1.0):
            with self.assertRaises(ValueError):
                fit(self.net, self.train, k)
        bank = fit(self.net, self.train, 2)
        for rows in (
            torch.tensor([1, 1]),
            torch.tensor([-1, 0]),
            torch.tensor([0.0, 1.0]),
        ):
            with self.assertRaises(ValueError):
                prepare(self.net, self.x, {**bank, "rows": rows})
        for x in (self.x[:0], self.x.double(), self.x[0], self.x * float("inf")):
            with self.assertRaises(ValueError):
                prepare(self.net, x, bank)
        d = prepare(self.net, self.x, bank)
        for fn in (forward, folded):
            for delta, w in (
                (d["z"][:1], self.w),
                (d["z"], self.w.double()),
                (d["z"] * float("nan"), self.w),
            ):
                with self.assertRaises(ValueError):
                    fn(d, delta, w)
            with self.assertRaises(ValueError):
                fn({**d, "down": d["down"].T}, d["z"], self.w)
            with torch.autocast("cpu"), self.assertRaises(ValueError):
                fn(d, d["z"], self.w)
