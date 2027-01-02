"""CPU-only synthetic checks for the Dory adapter and its matched ridge controls."""

import unittest

import numpy as np
import rtm_repair_memodaydory_fit as fit

try:
    import torch
except ImportError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_model import Dory, parallel, recurrent


class Ridge(unittest.TestCase):
    def test_primal_solution(self):
        rng = np.random.default_rng(837)
        x = rng.normal(size=(13, 5))
        y = rng.normal(size=13)
        for grad in (None, rng.normal(size=(13, 7))):
            with self.subTest(tangent=grad is not None):
                coef, basis, pred = fit.solve(x, y, grad)
                if grad is None:
                    v = np.eye(1)
                    g = np.ones((len(x), 1))
                else:
                    # SVD and the primal design have neither the eigensolver
                    # nor the example-by-example kernel used by the fitter.
                    v = np.linalg.svd(grad, full_matrices=False)[2][:4]
                    g = grad @ v.T
                design = np.einsum("ij,ik->ijk", x, g).reshape(len(x), -1)
                penalty = 0.1 * np.mean(np.linalg.norm(g, axis=1) ** 2)
                primal = np.linalg.solve(
                    design.T @ design + penalty * np.eye(design.shape[1]),
                    design.T @ y,
                )
                np.testing.assert_allclose(pred, design @ primal, atol=1e-11, rtol=0)
                # Basis signs and order may differ, compare full state maps.
                np.testing.assert_allclose(
                    coef @ basis, primal.reshape(x.shape[1], -1) @ v, atol=1e-6
                )
                np.testing.assert_allclose(basis.T @ basis, v.T @ v, atol=1e-6)

    def test_zero_residual_and_degenerate_gradient(self):
        x = np.eye(7)
        y = np.zeros(7)
        for g in (None, np.eye(7)):
            coef, _, pred = fit.solve(x, y, g)
            np.testing.assert_array_equal(coef, 0)
            np.testing.assert_array_equal(pred, 0)
        with self.assertRaises(ValueError):
            fit.solve(x, y, np.zeros((7, 5)))


@unittest.skipIf(torch is None, "Requires PyTorch")
class DoryMath(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator(device="cpu").manual_seed(946)

    def rand(self, *shape):
        return torch.randn(
            *shape, dtype=torch.float64, generator=self.rng, device="cpu"
        )

    def test_scan_outputs_and_gradients(self):
        for length, steps, heads in ((1, 3, 2), (7, 1, 4), (5, 3, 6)):
            with self.subTest(length=length, steps=steps, heads=heads):
                data = (
                    self.rand(2, length, 2, 4),
                    self.rand(2, length, steps, 2, 4),
                    self.rand(2, length, steps, heads, 3),
                    -self.rand(2, length, heads).abs(),
                    self.rand(2, length, steps, heads).sigmoid(),
                )
                cotangent = self.rand(2, length, heads, 3)

                def evaluate(fn, data=data, cotangent=cotangent):
                    inputs = [x.clone().requires_grad_() for x in data]
                    out = fn(*inputs)
                    return out, *torch.autograd.grad(out, inputs, cotangent)

                left, right = evaluate(parallel), evaluate(recurrent)
                for a, b in zip(left, right, strict=True):
                    torch.testing.assert_close(a, b, atol=1e-11, rtol=1e-10)

    def test_scan_causality(self):
        data = (
            self.rand(2, 6, 2, 5),
            self.rand(2, 6, 3, 2, 5),
            self.rand(2, 6, 3, 4, 3),
            -self.rand(2, 6, 4).abs(),
            self.rand(2, 6, 3, 4).sigmoid(),
        )
        for fn in (parallel, recurrent):
            before = fn(*(v[:, :3] for v in data))
            torch.testing.assert_close(fn(*data)[:, :3], before)

    def test_features_and_shift(self):
        x = self.rand(2, 6, 5)
        original = x.clone()
        pos = core.positions(torch.tensor([[5, 0, 3], [4, 3, 1]]))
        i, last, a, b = pos
        f = core.features(x, pos)
        self.assertEqual(f.shape, (2, 11))
        for block, value in (
            (f[:, :5], x[i, last]),
            (f[:, 5:10], x[i, a] - x[i, b]),
        ):
            torch.testing.assert_close(block, value / value.norm(dim=1, keepdim=True))
        torch.testing.assert_close(f[:, -1], x.new_ones(2))
        flipped = core.features(x, (i, last, b, a))
        torch.testing.assert_close(flipped[:, 5:10], -f[:, 5:10])
        removed = f.clone()
        removed[:, 5:10] = 0
        torch.testing.assert_close(core.features(x, pos, remove=True), removed)
        delta = self.rand(2, 5)
        shifted = core.shifted(x, pos, delta)
        expected = torch.zeros_like(x)
        expected[i, last] = delta
        torch.testing.assert_close(shifted - original, expected)
        torch.testing.assert_close(x, original, atol=0, rtol=0)
        self.assertNotEqual(x.data_ptr(), shifted.data_ptr())

    def test_writer_budget(self):
        pos = core.positions(torch.tensor([[2, 0, 1]] * 4))
        state = self.rand(4, 3, 7)
        state[:, 2] = 0
        state[:3, 2, 0] = 20
        features = torch.eye(4, dtype=state.dtype)
        coef = torch.diag(state.new_tensor([0.0, 0.25, 7.0, 3.0]))
        basis = torch.eye(4, 7, dtype=state.dtype)
        change = core.writer(state, pos, features, (coef, basis))
        expected = state.new_tensor([0.0, 0.25, 1.0, 0.0])
        torch.testing.assert_close(change, expected[:, None] * basis)

    def test_zero_intervention(self):
        # A single recurrent MLP exercises loop entry, update and exit with
        # an independent original buffer and a nonzero residual pathway.
        cfg = {
            "model_type": "dory2",
            "n_input_layers": 0,
            "n_recurrent_layers": 1,
            "n_output_layers": 0,
            "layer_types": ["mlp"],
            "hidden_act": "relu2",
            "loop_input_mixing": True,
            "rms_norm_eps": 1e-5,
            "loop_conditioning_max_loops": 3,
            "loop_conditioning_hidden_size": 4,
        }
        w = {
            "model.embed_tokens.weight": self.rand(10, 4),
            "model.loop_conditioner.mlp.0.weight": self.rand(4, 8),
            "model.state_update.base_alpha_raw": self.rand(4),
        }
        for key in ("layers.0.norm", "loop_seam.entry_norm", "norm_f"):
            w[f"model.{key}.weight"] = torch.ones(4, dtype=torch.float64)
        for key in (
            "loop_conditioner.mlp.2",
            "loop_seam.entry_gamma",
            "loop_seam.entry_beta",
            "loop_seam.exit_gate",
            "loop_seam.input_mix",
            "state_update.proj",
            "layers.0.mixer.down_proj",
            "layers.0.mixer.up_proj",
            "layers.0.loop_conditioning.gamma_head",
            "layers.0.loop_conditioning.beta_head",
            "layers.0.loop_conditioning.gate_head",
            "layers.0.loop_conditioning.adapter_gate",
            "layers.0.loop_conditioning.down_proj",
            "layers.0.loop_conditioning.up_proj",
        ):
            w[f"model.{key}.weight"] = self.rand(4, 4) * 0.2
        model = Dory(cfg, w)
        x = model.encode(torch.tensor([[1, 2, 3], [4, 5, 6]]))
        original = x.clone()
        pos = core.positions(torch.tensor([[2, 0, 1], [2, 1, 0]]))
        zero = x.new_zeros((2, 4))
        for loops in (1, 2):
            base = model.finish(x, loops)
            pre = model.finish(x, loops, state=core.shifted(x, pos, zero))
            post = model.finish(x, loops, after=lambda h: core.shifted(h, pos, zero))
            for candidate in (pre, post):
                torch.testing.assert_close(candidate, base, rtol=0, atol=0)
            edited = model.finish(x, loops, state=core.shifted(x, pos, self.rand(2, 4)))
            self.assertFalse(torch.equal(edited[:, 2], base[:, 2]))
            torch.testing.assert_close(edited[:, :2], base[:, :2], atol=0, rtol=0)
            torch.testing.assert_close(x, original, atol=0, rtol=0)
