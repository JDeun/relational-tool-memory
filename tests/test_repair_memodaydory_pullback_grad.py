"""Differentiate unrelated eight-wide random fixtures, never a text panel."""

import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    import rtm_repair_memodaydory_core as core
    from rtm_repair_memodaydory_head_toy import fixture
    from rtm_repair_memodaydory_model import Dory
    from rtm_repair_memodaydory_pullback_grad import jacobian
    from rtm_repair_memodaydory_site_model import Sites


@unittest.skipIf(torch is None, "requires torch")
class TestPullback(unittest.TestCase):
    PAIRS = ((5, 20), (20, 34), (34, 42))

    @staticmethod
    def perturbed(cfg, w, ids, loc, source, exit_layer, delta):
        pos = torch.arange(8), loc[:, 0]

        class Forward(Dory):
            def layer(self, x, j, cond=None):
                out = super().layer(x, j, cond)
                if j == source:
                    out[pos] += torch.as_tensor(delta, dtype=out.dtype)
                if j == exit_layer:
                    self.saved = out[pos].double().numpy()
                return out

        net = Forward(cfg, w)
        net.finish(net.encode(ids), 1)
        return net.saved

    def test_directional_derivative_crosses_both_seams(self):
        rng = np.random.default_rng(757681)
        b = rng.normal(size=8)
        direction = rng.normal(size=(8, 8))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        for dtype, seed, eps, tol in (
            (torch.float64, 757682, 1e-6, 1e-7),
            (torch.float32, 757683, 1e-3, 2e-3),
        ):
            cfg, w, ids, loc, _ = fixture(dtype, seed)
            w.pop("lm_head.weight")
            for source, exit_layer in self.PAIRS:
                args = cfg, w, ids, loc, source, exit_layer
                with self.subTest(dtype=dtype, source=source), torch.no_grad():
                    h, g, grad = jacobian(*args, b)
                    for arr in (h, g, grad):
                        self.assertEqual(arr.shape, (8, 8))
                        self.assertEqual(arr.dtype, np.float64)
                        self.assertTrue(np.isfinite(arr).all())
                    plus = self.perturbed(*args, eps * direction)
                    minus = self.perturbed(*args, -eps * direction)

                    def read(x):
                        return (x @ b) / np.linalg.norm(x, axis=1)

                    numeric = (read(plus) - read(minus)) / (2 * eps)
                    analytic = (grad * direction).sum(axis=1)
                    self.assertTrue((np.abs(analytic) > 1e-4).any())
                    np.testing.assert_allclose(analytic, numeric, rtol=tol, atol=tol)

    def test_dense_endpoints_match_packed_reference(self):
        b = np.linspace(-0.5, 0.75, 8)
        for dtype, seed, tol in (
            (torch.float64, 757684, 1e-12),
            (torch.float32, 757685, 2e-5),
        ):
            cfg, w, ids, loc, _ = fixture(dtype, seed)
            net = Sites(cfg, w)
            # The comparison uses just hidden states. Disable the output read.
            with patch.object(core, "margin", return_value=torch.zeros(8, dtype=dtype)):
                _, trace = net.sites(ids, loc, (5, 20, 34, 42))
            for source, exit_layer in self.PAIRS:
                h, g, _ = jacobian(cfg, w, ids, loc, source, exit_layer, b)
                for a, j in ((h, source), (g, exit_layer)):
                    np.testing.assert_allclose(
                        a, trace[j].double().numpy(), rtol=tol, atol=tol
                    )

    def test_row_isolation_and_zero_head(self):
        cfg, w, ids, loc, _ = fixture(torch.float64, 757686)
        b = np.linspace(0.01, 1, 8)
        delta = np.zeros((8, 8))
        delta[3] = 0.02 * b
        other = np.arange(8) != 3
        for pair in self.PAIRS:
            args = cfg, w, ids, loc, *pair
            _, g, grad = jacobian(*args, b)
            moved = self.perturbed(*args, delta)
            np.testing.assert_array_equal(g[other], moved[other])
            self.assertFalse(np.array_equal(g[3], moved[3]))
            altered = ids.clone()
            altered[3, loc[3, 0]] = (altered[3, loc[3, 0]] + 1) % 32
            _, _, grad2 = jacobian(cfg, w, altered, loc, *pair, b)
            np.testing.assert_array_equal(grad[other], grad2[other])
            np.testing.assert_array_equal(jacobian(*args, np.zeros(8))[2], 0)

    def test_invalid_shapes_and_nonfinite_head(self):
        cfg, w, ids, loc, _ = fixture(torch.float32, 757687)
        for a, b in ((5, 5), (-1, 42), (True, 4), (0, 52)):
            with self.assertRaises(ValueError):
                jacobian(cfg, w, ids, loc, a, b, np.ones(8))
        for bad in (np.zeros(7), np.ones(8, np.float32), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                jacobian(cfg, w, ids, loc, 5, 20, bad)
