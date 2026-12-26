"""Synthetic exhaustive risk checks of the shared-state sign identity."""

import unittest

import numpy as np
from rtm_repair_axis_check import bounds


class RepairAxisCheckTest(unittest.TestCase):
    def test_multiaxis_direct_exhaustive_comparison(self):
        rng = np.random.default_rng(6218)
        normal = rng.dirichlet(np.ones(10)).reshape(5, 2)
        mass = 0.75 * rng.dirichlet(np.ones(14), size=(2, 3)).reshape(2, 3, 2, 7)
        original = normal.copy(), mass.copy()
        cost, direction, request = bounds(normal, mass)
        self.assertEqual(cost.shape, (2, 3))
        self.assertEqual(direction.shape, (2, 3, 7))
        self.assertEqual(request.shape, (2, 3, 5, 7))
        self.assertEqual(direction.dtype, np.dtype(bool))
        self.assertEqual(request.dtype, np.dtype(bool))
        for i, j in np.ndindex(cost.shape):
            total = 0.25 * (0.1 + 0.04)
            for k in range(7):
                a, b = mass[i, j, :, k]
                self.assertEqual(direction[i, j, k], a >= b)
                for n, (p0, p1) in enumerate(normal):
                    fail_if_first = a * p0 + b * p1
                    fail_if_second = a * p1 + b * p0
                    self.assertEqual(
                        request[i, j, n, k], fail_if_first <= fail_if_second
                    )
                    total += min(fail_if_first, fail_if_second)
            self.assertAlmostEqual(cost[i, j], total, places=14)
        np.testing.assert_array_equal(normal, original[0])
        np.testing.assert_array_equal(mass, original[1])

    def test_empty_states_and_ties_choose_normal_and_first_field(self):
        normal = np.array([[0.25, 0], [0, 0.25], [0.25, 0.25], [0, 0]])
        mass = np.array([[0.25, 0, 0.125, 0], [0, 0.25, 0.125, 0]])
        cost, direction, request = bounds(normal, mass)
        self.assertEqual(np.shape(cost), ())
        self.assertAlmostEqual(cost, 0.035 + 0.25)
        np.testing.assert_array_equal(direction, [True, False, True, True])
        np.testing.assert_array_equal(
            request,
            [
                [False, True, True, True],
                [True, False, True, True],
                [True] * 4,
                [True] * 4,
            ],
        )

    def test_known_unknown_and_exchanged_directions(self):
        normal = np.array([[0, 1]])
        mass = np.array([[[0.75], [0]], [[0], [0.75]], [[0.375], [0.375]]])
        cost, direction, request = bounds(normal, mass)
        np.testing.assert_allclose(cost, [0.035, 0.035, 0.41], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(direction[:, 0], [True, False, True])
        np.testing.assert_array_equal(request[:, 0, :], direction)
        changed = bounds(normal[:, ::-1], mass[:, ::-1, :])
        np.testing.assert_array_equal(changed[0], cost)
        np.testing.assert_array_equal(changed[2], request)

    def test_invalid_shapes_and_individual_batch_normalization(self):
        x = np.full((2, 2), 0.25)
        m = np.full((2, 2), 0.1875)
        for a, b in (
            (x[:, 0], m),
            (x.T[:, :1], m),
            (x[:0], m),
            (x[None], m),
            (x, m[0]),
            (x, m[:1]),
            (x, m[:, :0]),
            (x * 0, m),
            (x, m * 2),
            (x, np.stack([m * 0.5, m * 1.5])),
            (x * np.nan, m),
            (x, m * np.inf),
            (x.astype(str), m),
            (np.array([[-0.25, 0.5], [0.25, 0.5]]), m),
            (x, np.array([[-0.125, 0.375], [0.25, 0.25]])),
        ):
            with self.assertRaises(ValueError):
                bounds(a, b)
