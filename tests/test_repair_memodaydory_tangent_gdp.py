"""Single-token layer-46 bounds against synthetic parallel and serial probes."""

import itertools
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None
else:
    from rtm_repair_memodaydory_tangent_gdp import _support, bound
    from rtm_repair_memodaydory_tangent_suffix import _fixture


def residual(x, serial):
    net, cond = _fixture(serial)
    rows = torch.from_numpy(x.reshape(-1, 1, 8))
    with torch.no_grad():
        update = net.layer(rows, 46, cond) - rows
    return update.numpy().reshape(x.shape)


def probes(rng, h, radius):
    direction = rng.normal(size=(len(h), 72, 8))
    direction /= np.linalg.norm(direction, axis=2, keepdims=True)
    direction[:, :8] = np.eye(8)
    direction[:, 8:16] = -np.eye(8)
    direction[:, 48:] *= rng.uniform(size=(len(h), 24, 1))
    direction[:, -1] = 0.0
    return h[:, None] + radius[:, None, None] * direction


@unittest.skipIf(torch is None, "requires torch")
class TangentGDP(unittest.TestCase):
    def test_zero_radius_is_tight_for_unperturbed_inputs(self):
        rng = np.random.default_rng(132)
        h, w = rng.normal(size=(2, 24, 8))
        h[0] = 0
        h[1] *= 1e-9
        h[2] *= 20
        w[3] = 0
        projection, norm = bound(h, np.zeros(len(h)), w)
        self.assertEqual(projection[3], 0.0)
        for serial in (False, True):
            y = residual(h, serial)
            for limit, measured in (
                (projection, abs((w * y).sum(axis=-1))),
                (norm, np.linalg.norm(y, axis=1)),
            ):
                self.assertEqual(limit.dtype, np.float64)
                self.assertEqual(limit.shape, (len(h),))
                self.assertTrue((limit >= measured).all())
                np.testing.assert_allclose(limit, measured, atol=1e-8, rtol=1e-8)

    def test_random_boundary_interior_and_large_balls(self):
        rng = np.random.default_rng(368)
        h, w = rng.normal(size=(2, 40, 8))
        h[:6] = 0
        h[6:12] *= 1e-4
        radius = rng.uniform(0.08, 0.2, len(h)) * np.linalg.norm(h, axis=1)
        radius[:6] = [0, 1e-8, 0.005, 0.05, 2, 1000]
        radius[12:19] = [1e-10, 0.01, 0.2, 0.8, 1, 1.5, 20] * np.linalg.norm(
            h[12:19], axis=1
        )
        snapshot = (h.copy(), radius.copy(), w.copy())
        x = probes(rng, h, radius)
        for serial in (True, False):
            y = residual(x, serial)
            for direction in (w, w[0]):
                projection, norm = bound(h, radius, direction)
                broadcast = np.broadcast_to(direction, h.shape)
                measured = abs((broadcast[:, None, :] * y).sum(-1))
                self.assertTrue((measured <= projection[:, None]).all())
                self.assertTrue((np.linalg.norm(y, axis=2) <= norm[:, None]).all())
                self.assertTrue(
                    np.isfinite(projection).all() and np.isfinite(norm).all()
                )
        for a, b in zip(snapshot, (h, radius, w), strict=True):
            np.testing.assert_array_equal(a, b)

    def test_separating_directions_certify_small_readouts(self):
        rng = np.random.default_rng(104)
        h = rng.normal(size=(32, 8))
        h[:, 0] = 0
        center_axis = h / np.linalg.norm(h, axis=1, keepdims=True)
        h = center_axis * 6
        radius = np.full(len(h), 0.08 * 6)
        readout = np.eye(8)[0]
        certified = np.ones(len(h), dtype=bool)
        for sign in (1, -1):
            direction = sign * readout - 0.25 * center_axis
            projection, _ = bound(h, radius, direction)
            upper = (
                (h * direction).sum(1)
                + radius * np.linalg.norm(direction, axis=1)
                + projection
            )
            certified &= upper < 0
        self.assertTrue(certified.any())
        # On certified rows both signs satisfy ±w·y < .25 unit(h)·y.
        x = probes(rng, h[certified], radius[certified])
        y = x + residual(x, True)
        self.assertTrue((abs(y @ readout) < 0.25 * np.linalg.norm(y, axis=2)).all())

    def test_direction_scaling_and_row_independence(self):
        rng = np.random.default_rng(51)
        h, w = rng.normal(size=(2, 9, 8))
        radius = np.linspace(0.01, 0.7, len(h))
        p, n = bound(h, radius, w)
        factors = np.array([-1e180, 1e-180, -1, 0, 3, -5, 9, 0.2, -0.3])
        other, other_norm = bound(h, radius, w * factors[:, None])
        np.testing.assert_allclose(other, p * abs(factors), atol=0, rtol=1e-11)
        np.testing.assert_array_equal(n, other_norm)
        selected = [4, 7, 0]
        smaller = bound(h[selected], radius[selected], w[selected])
        np.testing.assert_allclose(
            smaller, (p[selected], n[selected]), atol=1e-12, rtol=1e-12
        )

    def test_group_rms_support_covers_box_corners(self):
        rng = np.random.default_rng(339)
        lo = rng.normal(size=(18, 2, 4))
        hi = lo + rng.uniform(size=lo.shape)
        c = rng.normal(size=lo.shape)
        eps = 4e-5
        support = _support(lo, hi, c, eps)
        for corner in itertools.product((False, True), repeat=4):
            point = np.where(corner, lo, hi)
            dot = (point * c).sum(-1) / np.sqrt((point**2).sum(-1) + eps)
            self.assertTrue((dot <= support + 1e-12).all())

    def test_malformed(self):
        h = np.ones((2, 8))
        radius = np.zeros(2)
        w = np.ones(8)
        for i, bad in (
            (0, h[:0]),
            (0, h[:, 1:]),
            (0, h.astype(np.float32)),
            (0, h * np.nan),
            (1, radius[:, None]),
            (1, radius - 1),
            (1, radius.astype(int)),
            (2, None),
            (2, w[None]),
            (2, w * np.inf),
            (2, w[:-1]),
        ):
            args = [h, radius, w]
            args[i] = bad
            with self.assertRaises(ValueError):
                bound(*args)
