"""Synthetic forward state propagation with explicit small path enumeration."""

import unittest
from itertools import product

import numpy as np
from rtm_repair_switch_check import paths


def fixture():
    rng = np.random.default_rng(6193)
    kernel = rng.dirichlet([1, 2, 3], size=(2, 2, 3))
    reward = rng.random((2, 2, 3, 2))
    schedule = np.array([[0, 1, 0, 1], [0, 1, 1, 0], [1, 1, 1, 0]])
    return kernel, reward, schedule


class RepairSwitchCheckTest(unittest.TestCase):
    def test_all_paths_and_prefix_causality(self):
        kernel, reward, schedule = fixture()
        originals = [x.copy() for x in (kernel, reward, schedule)]
        before, values, after = paths(kernel, reward, schedule, 2)
        self.assertEqual(before.shape, (3, 4, 2, 3))
        self.assertEqual(values.shape, (3, 4, 2, 2))
        self.assertEqual(after.shape, (3, 2, 3))
        expected = [np.zeros_like(x) for x in (before, values, after)]
        for s, row in enumerate(schedule):
            for arm in range(2):
                for tail in product(range(3), repeat=len(row)):
                    states = (2, *tail)
                    mass = 1.0
                    for t, world in enumerate(row):
                        mass *= kernel[world, arm, states[t], states[t + 1]]
                    for t, world in enumerate(row):
                        expected[0][s, t, arm, states[t]] += mass
                        expected[1][s, t, arm] += mass * reward[world, arm, states[t]]
                    expected[2][s, arm, states[-1]] += mass
        for actual, target in zip((before, values, after), expected, strict=True):
            np.testing.assert_allclose(actual, target, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(before[0, :3], before[1, :3])
        np.testing.assert_array_equal(values[0, :2], values[1, :2])
        for x, original in zip((kernel, reward, schedule), originals, strict=True):
            np.testing.assert_array_equal(x, original)

    def test_reward_precedes_transition_and_bool_schedule(self):
        # Each direction resets the state to its own index. The two reward
        # columns identify the previous state and the current direction.
        kernel = np.array([[[[1, 0], [1, 0]]], [[[0, 1], [0, 1]]]])
        reward = np.array([[[[0, 0], [1, 0]]], [[[0, 1], [1, 1]]]])
        before, values, after = paths(
            kernel, reward, [[True, False, True]], np.int64(0)
        )
        np.testing.assert_array_equal(before[0, :, 0], [[1, 0], [0, 1], [1, 0]])
        np.testing.assert_array_equal(values[0, :, 0], [[0, 1], [1, 0], [0, 1]])
        np.testing.assert_array_equal(after, [[[0, 1]]])

    def test_probability_conservation(self):
        kernel, reward, _ = fixture()
        before, values, after = paths(kernel, reward, np.tile([1, 0], (3, 512)), 1)
        for mass in (before, after):
            np.testing.assert_allclose(mass.sum(axis=-1), 1, atol=1e-12, rtol=0)
        self.assertTrue(((values >= 0) & (values <= 1)).all())

    def test_bad_data(self):
        k, r, s = fixture()
        for args in (
            (k[0], r, s, 0),
            (k[..., :2], r, s, 0),
            (k, r[..., :1], s, 0),
            (k * 0.99, r, s, 0),
            (np.full_like(k, np.nan), r, s, 0),
            (k, np.full_like(r, np.inf), s, 0),
            (k, r + 1, s, 0),
            (k, -r, s, 0),
            (k, r, s[:, :0], 0),
            (k, r, s[0], 0),
            (k, r, 1 + s, 0),
            (k, r, s.astype(float), 0),
            (k, r, s, -1),
            (k, r, s, 3),
            (k, r, s, 1.0),
            (k, r, s, True),
        ):
            with self.assertRaises(ValueError):
                paths(*args)
        k[1, 1, 2] = [-0.01, 0.5, 0.51]
        with self.assertRaises(ValueError):
            paths(k, r, s, 0)
