"""Check the nine-level posterior write and all twelve comparisons on toy data."""

import unittest

import numpy as np
from rtm_repair_memodaytrustscale_counts import contexts, routes


def directions():
    rng = np.random.default_rng(1773)
    shape = (2, 3, 2, 4, 32)
    old = rng.choice([-1, 1], (2, 32))
    independent = rng.random(shape)
    joint = rng.random(shape)
    primary = rng.integers(9, size=shape, dtype=np.uint8)
    return old, independent, joint, primary


def toy():
    rng = np.random.default_rng(728)
    scores = rng.integers(-1, 2, (2, 7, 3, 9, 16, 16)).astype(np.float32)
    indices = rng.integers(27, size=(6, 2, 3, 2, 4, 32), dtype=np.uint8)
    truth = rng.choice([-1, 1], (2, 2, 32))
    labels = rng.random((16, 16, 2)) > 0.5
    return scores, indices, truth, labels


class Directions(unittest.TestCase):
    def test_all_routes(self):
        old, independent, joint, primary = directions()
        actual = routes(old, independent, joint, primary)
        self.assertEqual(actual.dtype, np.uint8)
        expected = np.empty((6, *primary.shape), dtype=np.uint8)
        for idx in np.ndindex(primary.shape):
            h = int(old[idx[0], idx[-1]])
            bank, source = divmod(int(primary[idx]), 3)
            delta = 4 * h * (1 - 2 * float(joint[idx]))
            other = 4 * h * (1 - 2 * float(independent[idx]))
            sign = (delta > 0) - (delta < 0)
            changes = [
                round(delta),
                2 * sign,
                4 * sign,
                round(other),
                2 * (source - 1),
                -round(delta),
            ]
            expected[(slice(None), *idx)] = 9 * bank + 4 + np.array(changes)
        np.testing.assert_array_equal(actual, expected)

    def test_half_even_rounding_and_sign(self):
        old, independent, joint, primary = directions()
        old[0].fill(1)
        old[1].fill(-1)
        joint[..., :11] = np.array([0, 1, 3, 5, 7, 8, 9, 11, 13, 15, 16]) / 16
        primary.fill(6)
        ticks = routes(old, independent, joint, primary) % 9
        expected = [8, 8, 6, 6, 4, 4, 4, 2, 2, 0, 0]
        np.testing.assert_array_equal(ticks[0, 0, 0, 0, 0, :11], expected)
        np.testing.assert_array_equal(ticks[0, 1, 0, 0, 0, :11], expected[::-1])
        np.testing.assert_array_equal(ticks[1, 0, 0, 0, 0, 4:7], [6, 4, 2])
        np.testing.assert_array_equal(ticks[2, 0, 0, 0, 0, 4:7], [8, 4, 0])
        np.testing.assert_array_equal(ticks[4], 2)
        np.testing.assert_array_equal(ticks[0] + ticks[5], 8)

    def test_invalid(self):
        for i, invalid in enumerate((0, -0.01, np.nan, 9)):
            with self.subTest(field=i), self.assertRaises(ValueError):
                args = directions()
                args[i].flat[0] = invalid
                routes(*args)
        old, independent, joint, primary = directions()
        with self.assertRaises(ValueError):
            routes(old, independent, joint.astype(np.float32), primary)


class Counts(unittest.TestCase):
    def test_individual_answers(self):
        scores, indices, truth, labels = toy()
        actual = contexts(scores, indices, truth, labels)
        self.assertEqual(actual.dtype, np.float64)
        expected = np.zeros((2, 3, 12, 2, 16))
        for h, r, twin, site in np.ndindex(2, 3, 2, 32):
            ctx = site % 16
            target = labels[ctx, :, int(truth[h, twin, site] < 0)]
            for j in range(12):
                arm = j if j < 7 else 0
                rule = max(0, j - 6)
                bank, tick = divmod(int(indices[rule, h, r, twin, 1, site]), 9)
                predictions = scores[:, arm, bank, tick, ctx] > 0
                expected[:, r, j, h, ctx] += (predictions == target).sum(-1) / 2
        np.testing.assert_array_equal(actual, expected)

    def test_normalization_and_ties(self):
        scores, indices, truth, labels = toy()
        scores.fill(0)
        labels.fill(False)
        scores[1] = 1
        result = contexts(scores, indices, truth, labels)
        np.testing.assert_array_equal(result[0].sum(-1), 512)
        np.testing.assert_array_equal(result[1], 0)

    def test_invalid(self):
        for i, invalid in enumerate((np.nan, 27, 0, 2)):
            with self.subTest(field=i), self.assertRaises(ValueError):
                args = list(toy())
                if i == 3:
                    args[i] = args[i].astype(np.uint8)
                args[i].flat[0] = invalid
                contexts(*args)
