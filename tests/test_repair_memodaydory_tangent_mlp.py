"""Local coverage tests with arbitrary inputs and the frozen toy MLP blocks."""

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_tangent_mlp import _secants, enclose
    from rtm_repair_memodaydory_tangent_suffix import _fixture


def evaluate(x):
    net, condition = _fixture(True)
    state = torch.from_numpy(x.reshape(-1, 1, 8))
    states = []
    with torch.no_grad():
        for layer in (43, 44, 45):
            state = net.layer(state, layer, condition)
            states.append(state[:, 0].numpy())
    return np.stack(states, axis=1).reshape(*x.shape[:-1], 3, 8)


@unittest.skipIf(torch is None, "requires torch")
class TangentMLP(unittest.TestCase):
    def test_centers_and_tightness(self):
        h = 3 * np.eye(8)
        radius = 0.05 * np.linalg.norm(h, axis=1)
        original = h.copy(), radius.copy()
        centers, radii = enclose(h, radius)
        self.assertEqual(centers.shape, (8, 3, 8))
        self.assertEqual(radii.shape, (8, 3))
        self.assertEqual(centers.dtype, np.float64)
        self.assertEqual(radii.dtype, np.float64)
        np.testing.assert_allclose(centers, evaluate(h), atol=1e-13, rtol=1e-13)
        # Reject trivially large global bounds on ordinary, small input balls.
        self.assertTrue((radii > 0).all() and (radii[:, -1] < 5 * radius).all())
        np.testing.assert_array_equal(h, original[0])
        np.testing.assert_array_equal(radius, original[1])
        centers.fill(np.nan)
        radii.fill(np.inf)
        fresh, small = enclose(h, np.zeros_like(radius))
        np.testing.assert_allclose(fresh, evaluate(h), atol=1e-13, rtol=1e-13)
        self.assertTrue((small >= 0).all() and (small < 1e-9).all())

    def test_perturbations_on_boundary_and_inside(self):
        rng = np.random.default_rng(753)
        h = rng.normal(size=(24, 8)) * np.geomspace(0.001, 10, 24)[:, None]
        h[::8] = 0
        net, _ = _fixture(True)
        s = np.sqrt((h**2).sum(1) + 8 * net.c["rms_norm_eps"])
        t = np.array([0, 0.05, 0.001, 0.35, 1 - 1e-12, 1, 1 + 1e-12, 3])
        r = s * np.tile(t, 3)
        centers, radii = enclose(h, r)
        random = rng.normal(size=(len(h), 64, 8))
        random /= np.linalg.norm(random, axis=-1, keepdims=True)
        random[:, 32:] *= rng.uniform(size=(len(h), 32, 1))
        axes = np.broadcast_to(np.vstack((np.eye(8), -np.eye(8))), (len(h), 16, 8))
        directions = np.concatenate((random, axes), axis=1)
        x = h[:, None] + r[:, None, None] * directions
        # Add a radial point, exactly zero whenever the input ball contains it.
        radial = (
            h
            * np.maximum(0, 1 - r / np.maximum(1e-30, np.linalg.norm(h, axis=1)))[
                :, None
            ]
        )
        probes = np.concatenate((x, radial[:, None]), axis=1)
        actual = evaluate(probes)
        distance = np.linalg.norm(actual - centers[:, None], axis=-1)
        self.assertTrue(np.isfinite(radii).all())
        self.assertTrue((distance <= radii[:, None]).all())

    def test_secants_across_kinks_and_zero_width(self):
        z = np.array([-2.0, -1, -0.4, 0, 0.3, 1, 2])
        for w in (0.0, 0.25, 1.0, 3.0):
            mid, half = _secants(z, np.full_like(z, w))
            self.assertTrue((half >= 0).all())
            for step in np.linspace(-w, w, 17):
                if step:
                    slope = (
                        np.maximum(0, z + step) ** 2 - np.maximum(0, z) ** 2
                    ) / step
                else:
                    slope = 2 * np.maximum(z, 0)
                self.assertTrue((np.abs(slope - mid) <= half + 1e-14).all())

    def test_invalid(self):
        x, r = np.eye(8), np.ones(8)
        for bad in (
            x[:0],
            x[:, :-1],
            x[0],
            x.astype(np.float32),
            x * np.nan,
            x.tolist(),
        ):
            with self.assertRaises(ValueError):
                enclose(bad, r)
        for bad in (r[:7], r[:, None], -r, r.astype(np.float32), r * np.inf, 0.1):
            with self.assertRaises(ValueError):
                enclose(x, bad)
