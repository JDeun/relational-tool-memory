"""Causal attention and marker-write checks using only tiny synthetic tensors."""

import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_scope_native as scope
    from rtm_repair_memodaydory_model import Dory


@unittest.skipIf(torch is None, "requires torch")
class ScopeNative(unittest.TestCase):
    def rand(self, *shape):
        return torch.randn(shape, generator=self.generator)

    def setUp(self):
        self.generator = torch.Generator().manual_seed(991541)
        self.h = self.rand(3, 7, 11)
        self.slots = torch.tensor([[0, 1], [3, 0], [2, 1]])
        self.queries = torch.tensor([[2, 4, 6], [6, 4, 4], [3, 5, 4]])
        self.index = torch.tensor([1, 0, 2, 0])
        self.net = self.make_net(8, 2, 3, True)

    def make_net(self, nk, reps, d, bias):
        cfg = {
            "model_type": "dory2",
            "hidden_act": "relu2",
            "n_input_layers": 6,
            "n_recurrent_layers": 1,
            "n_output_layers": 1,
            "loop_input_mixing": True,
            "num_key_value_heads": nk,
            "num_attention_heads": nk * reps,
            "head_dim": d,
            "rms_norm_eps": 0.01,
            "hidden_size": 11,
            "layer_types": ["full_attention"] * 8,
        }
        weights = {"model.layers.5.norm.weight": self.rand(11)}
        for tag in "qkv":
            size = nk * d * (reps if tag == "q" else 1)
            name = f"model.layers.5.mixer.{tag}_proj"
            weights[name + ".weight"] = self.rand(size, 11) / 3
            if bias:
                weights[name + ".bias"] = self.rand(size)
        # An identity output projection exposes all heads in the native oracle.
        weights["model.layers.5.mixer.o_proj.weight"] = torch.eye(nk * d * reps)
        return Dory(cfg, weights)

    def prepare(self):
        return scope.prepare(self.net, self.h, self.slots, self.queries)

    def test_matches_full_gqa(self):
        for nk, reps, d, bias, groups in (
            (8, 2, 3, True, [0, 2, 4, 6]),
            (4, 1, 5, False, [0, 1, 2, 3]),
            (7, 3, 2, False, [0, 1, 3, 5]),
        ):
            self.net = self.make_net(nk, reps, d, bias)
            data = self.prepare()
            self.assertEqual(data["q"].shape, (3, 3, 4, d))
            for key in ("key", "value"):
                self.assertEqual(data[key].shape, (3, 4, 7, d))
            x = self.net.norm(self.h) * self.net.w["model.layers.5.norm.weight"]
            full = self.net.mix(x, "model.layers.5.mixer.", "full_attention").unflatten(
                -1, (nk * reps, d)
            )
            full = full[torch.arange(3)[:, None], self.queries]
            expected = full[:, :, [g * reps for g in groups]]
            zero = torch.zeros(3, 2, 4, d)
            for mode in (True, False):
                answer, p = scope.forward(
                    data, torch.arange(3), zero, zero, folded=mode
                )
                torch.testing.assert_close(answer, expected, atol=3e-6, rtol=1e-5)
                self.assertEqual(p.shape, (3, 3, 4, 2))
                self.assertTrue((p.sum(-1) <= 1.000001).all())

    def test_gradients_and_no_full_cache(self):
        original = self.prepare()
        for dtype, tol in ((torch.float32, 5e-6), (torch.float64, 1e-12)):
            data = {
                k: (v.to(dtype) if v.is_floating_point() else v)
                for k, v in original.items()
            }
            small = {k: v for k, v in data.items() if k not in scope.REFERENCE}
            dk, dv = [
                self.rand(4, 2, 4, 3).to(dtype).requires_grad_() for _ in range(2)
            ]
            actual = scope.forward(small, self.index, dk, dv)
            expected = scope.forward(data, self.index, dk, dv, folded=False)
            grad = [self.rand(*v.shape).to(dtype) for v in actual]
            for pair in (actual, expected):
                self.assertEqual(pair[0].dtype, dtype)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=tol, rtol=tol)
            ga, gb = [
                torch.autograd.grad(pair, (dk, dv), grad_outputs=grad)
                for pair in (actual, expected)
            ]
            for a, b in zip(ga, gb, strict=True):
                self.assertGreater(float(a.abs().sum()), 0)
                torch.testing.assert_close(a, b, atol=tol, rtol=tol)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda k, v: scope.forward(small, self.index, k, v),
                (dk, dv),
                fast_mode=True,
            )
        )

    def test_time_and_slot_order(self):
        data = self.prepare()
        dk, dv = self.rand(3, 2, 4, 3), self.rand(3, 2, 4, 3)
        rows = torch.arange(3)
        swapped = scope.prepare(self.net, self.h, self.slots.flip(1), self.queries)
        self.h[0, 3:] = self.rand(4, 11)
        future = self.prepare()
        for mode in (True, False):
            out, p = scope.forward(data, rows, dk, dv, folded=mode)
            after, r = scope.forward(future, rows, dk, dv, folded=mode)
            torch.testing.assert_close(out[0, 0], after[0, 0])
            torch.testing.assert_close(p[0, 0], r[0, 0])
            self.assertFalse(torch.equal(out[0, 1], after[0, 1]))
            rev, s = scope.forward(swapped, rows, dk.flip(1), dv.flip(1), folded=mode)
            torch.testing.assert_close(out, rev)
            torch.testing.assert_close(p, s.flip(-1))

    def test_invalid_inputs(self):
        data = self.prepare()
        dk = self.rand(4, 2, 4, 3)
        for idx, k, v in (
            (self.index, dk, dk.double()),
            (self.index, dk[:, :1], dk),
            (self.index - 1, dk, dk),
        ):
            with self.assertRaises(ValueError):
                scope.forward(data, idx, k, v)
        for slots in (
            self.slots.float(),
            self.slots - 1,
            self.slots * 0,
            self.slots + 1,
        ):
            with self.assertRaises(ValueError):
                scope.prepare(self.net, self.h, slots, self.queries)
        self.net = self.make_net(3, 2, 3, True)
        with self.assertRaises(ValueError):
            self.prepare()
