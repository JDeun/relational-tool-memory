"""Synthetic dense and spectral checks for the shared layer replacement."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_ladder_bridge import apply, fit


def normalize(a):
    a = a.astype(np.float64)
    lengths = np.sqrt((a * a).sum(axis=-1, keepdims=True))
    return a / np.where(lengths == 0, 1, lengths)


@unittest.skipIf(torch is None, "requires torch")
class LadderBridge(unittest.TestCase):
    def test_primal_fit_and_holdout(self):
        rng = np.random.default_rng(20112)
        for d in (7, 25):
            with self.subTest(width=d):
                x, z = rng.standard_normal((2, 48, d), dtype=np.float32)
                x[0] = 0
                z[1] = 0
                h = rng.standard_normal((6, d), dtype=np.float32)
                w = fit(x, z)
                shapes = {
                    "center": (d,),
                    "residual": (d,),
                    "scale": (),
                    "left": (d, 16),
                    "right": (16, d),
                }
                self.assertEqual(set(w), set(shapes))
                for name, shape in shapes.items():
                    self.assertEqual(w[name].shape, shape)
                    self.assertEqual(w[name].dtype, np.float32)
                a = normalize(x)
                y = normalize(z) - a
                c, r = a.mean(0), y.mean(0)
                f = a - c
                gram = f.T @ f
                coef = np.linalg.solve(gram + np.eye(d), f.T @ (y - r))
                if d > 16:
                    _, eigvec = np.linalg.eigh(gram)
                    top = eigvec[:, -16:]
                    projected = top @ (top.T @ coef)
                    self.assertGreater(np.linalg.norm(projected - coef), 1e-5)
                    coef = projected
                np.testing.assert_allclose(w["left"] @ w["right"], coef, atol=2e-7)
                scale = np.linalg.norm(z.astype(float), axis=1).mean()
                ref = scale * normalize(normalize(h) + r + (normalize(h) - c) @ coef)
                src = torch.from_numpy(h.copy()).requires_grad_()
                actual = apply(src, w)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertFalse(actual.requires_grad)
                np.testing.assert_allclose(actual.numpy(), ref, atol=2e-6, rtol=2e-6)
                np.testing.assert_array_equal(src.detach().numpy(), h)
                torch.testing.assert_close(
                    actual,
                    apply(src, {k: torch.from_numpy(v) for k, v in w.items()}),
                    rtol=0,
                    atol=0,
                )

    def test_zero_and_singleton_support(self):
        x = np.zeros((1, 3), np.float32)
        y = np.array([[3, 4, 0]], np.float32)
        zero = fit(x, x)
        self.assertFalse(apply(torch.from_numpy(y), zero).any())
        w = fit(x, y)
        self.assertFalse(w["right"].any())
        np.testing.assert_allclose(apply(torch.from_numpy(x), w).numpy(), y, atol=1e-6)

    def test_nonfinite_shapes_and_dtype(self):
        a = np.ones((2, 5), np.float32)
        for b in (a.astype(float), a[:1], a[:, :0], a * np.nan):
            with self.assertRaises(ValueError):
                fit(a, b)
        w = fit(a, a)
        h = torch.from_numpy(a)
        for key, v in (
            ("scale", np.float32(-1.0)),
            ("right", np.zeros((5, 16), np.float32)),
            ("center", w["center"] * np.nan),
            ("residual", w["residual"].astype(float)),
        ):
            with self.assertRaises(ValueError):
                apply(h, {**w, key: v})
        for t in (h.double(), h * torch.inf, h[:0]):
            with self.assertRaises(ValueError):
                apply(t, w)
