"""Synthetic validation of held-tool basis fitting and coordinate updates."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_weave_basis import encode, fit, lift


@unittest.skipIf(torch is None, "requires torch")
class WeaveBasis(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12053)
        self.h = self.rng.standard_normal((8, 6, 2, 2, 19), dtype=np.float32)
        self.h[1, 2, 0, 1] = 0.0
        self.w = fit(self.h, 3)
        self.p = {key: torch.from_numpy(v) for key, v in self.w.items()}

    def test_training_covariance_and_signs(self):
        training = np.delete(self.h, 3, axis=0).astype(float).reshape(-1, 19)
        n = np.linalg.norm(training, axis=-1, keepdims=True)
        training /= np.where(n == 0, 1.0, n)
        mean = training.mean(axis=0)
        centered = training - mean
        vals, vecs = np.linalg.eigh(centered.T @ centered / len(training))
        basis = self.w["basis"]
        self.assertEqual(basis.shape, (19, 12))
        self.assertTrue(all(v.dtype == np.float64 for v in self.w.values()))
        np.testing.assert_allclose(self.w["center"], mean, atol=1e-14)
        np.testing.assert_allclose(
            self.w["scale"], np.sqrt(vals[::-1][:12]), atol=1e-14
        )
        np.testing.assert_allclose(
            abs(basis.T @ vecs[:, ::-1][:, :12]), np.eye(12), atol=1e-12
        )
        for v in basis.T:
            self.assertGreater(v[np.argmax(abs(v))], 0)

    def test_reencode_and_orthogonal_remainder(self):
        for shape in ((), (5,), (3, 2, 4)):
            x = torch.from_numpy(self.rng.normal(size=(*shape, 19)))
            x /= torch.linalg.vector_norm(x, dim=-1, keepdim=True)
            delta = torch.from_numpy(self.rng.normal(size=(*shape, 12)))
            old = encode(x, self.p)
            after = lift(x, delta, self.p)
            torch.testing.assert_close(
                encode(after, self.p), old + delta, rtol=1e-12, atol=1e-12
            )
            b = self.p["basis"]
            remainder = torch.eye(19, dtype=torch.float64) - b @ b.T
            torch.testing.assert_close(
                after @ remainder, x @ remainder, rtol=1e-12, atol=1e-12
            )
            torch.testing.assert_close(
                lift(x, torch.zeros_like(delta), self.p), x, rtol=0, atol=0
            )

    def test_held_rows_and_floor(self):
        self.h[3] = self.rng.standard_normal(self.h[3].shape, dtype=np.float32)
        after = fit(self.h, 3)
        for key, v in self.w.items():
            self.assertEqual(after[key].tobytes(), v.tobytes())
        self.h.fill(0)
        zeros = fit(self.h, 0)
        np.testing.assert_array_equal(zeros["scale"], np.full(12, 1e-4))
        self.assertFalse(zeros["center"].any())

    def test_guards(self):
        for h, t in (
            (self.h, 8),
            (self.h, True),
            (self.h.astype(float), 3),
            (self.h[..., :11], 3),
        ):
            with self.assertRaises(ValueError):
                fit(h, t)
        x = torch.ones((2, 19), dtype=torch.float64)
        with self.assertRaises(ValueError):
            encode(x.float(), self.p)
        with self.assertRaises(ValueError):
            lift(x, torch.ones(12, dtype=torch.float64), self.p)
        with self.assertRaises(ValueError):
            encode(x, {**self.p, "scale": self.p["scale"] * 0})
