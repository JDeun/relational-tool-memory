"""Synthetic tests of direction and size interventions for paired writes."""

import unittest

import numpy as np
from rtm_repair_memodaydory_orient import controls, predict
from rtm_repair_memodaydory_orientcheck import verify


def steps():
    step = np.zeros((2, 64, 4), np.float64)
    step[0, ::2, 0], step[0, 1::2, 1] = 3.0, 4.0
    step[1, ::2, 2], step[1, 1::2, 3] = 2.0, -1.0
    h = np.tile([65.0, 100.0], 32)
    return step, h


def synthetic():
    step, h = steps()
    d = 11
    raw = {
        "base": np.linspace(-1, 1, 64, dtype=np.float32),
        "pre": np.sin(np.arange(64 * d)).reshape(64, d).astype(np.float32),
        "norm": h.astype(np.float32),
    }
    group = np.repeat(np.arange(32) % 8, 2)
    # Reflect across the plane orthogonal to the all-ones direction, then
    # select different dense orthonormal rows in each fold.
    frame = np.eye(d) - 2.0 / d
    basis = np.stack([frame[np.arange(4) + k] for k in range(8)])
    scores = np.zeros((3, 2, 3, 64))
    for j, i in np.ndindex(2, 64):
        move = step[j, i] @ basis[group[i]]
        scores[2, j, 2, i] = raw["base"][i] + raw["pre"][i] @ move
    return raw, group, {"basis": basis, "scores": scores}, {"step": step}


class DirectionControls(unittest.TestCase):
    def test_orthogonal_and_unequal_lengths(self):
        step, h = steps()
        before = step.copy()
        result = controls(step, h)
        self.assertEqual(result.shape, (2, 5, 64, 4))
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(before, step)
        np.testing.assert_array_equal(result[:, 0], step)
        expected = np.array(
            [
                [[3.0, 0.0], [0.0, 4.0]],
                [[1.8, 2.4], [2.4, 3.2]],
                [[0.0, 3.0], [4.0, 0.0]],
                [[3.25, 0.0], [0.0, 3.5]],
                [[3.25, 0.0], [0.0, 3.0]],
            ]
        )
        np.testing.assert_allclose(result[0, :, :2, :2], expected, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(result[0, :, :, 2:], 0)
        np.testing.assert_allclose(
            result[1, 1, :2, 2:], np.array([[4.0, -2.0], [2.0, -1.0]]) / np.sqrt(5)
        )
        np.testing.assert_allclose(result[1, 2, :2, 2:], [[0.0, -2.0], [1.0, 0.0]])
        np.testing.assert_allclose(result[1, 3, :2, 2:], [[1.5, 0.0], [0.0, -1.5]])
        np.testing.assert_allclose(result[1, 4, :2, 2:], [[1.0, 0.0], [0.0, -2.0]])
        norms = np.linalg.norm(result, axis=-1)
        self.assertTrue((norms <= 0.05 * h + 1e-12).all())
        for j in (1, 2):
            np.testing.assert_allclose(norms[:, j], norms[:, 0], atol=1e-12, rtol=0)
        swap = np.arange(64) ^ 1
        np.testing.assert_allclose(controls(step[:, swap], h[swap]), result[:, :, swap])

    def test_zero_and_undefined_directions(self):
        step, h = steps()
        np.testing.assert_array_equal(controls(np.zeros_like(step), h), 0)
        for second in (-step[0, 0], np.zeros(4)):
            bad = step.copy()
            bad[0, 1] = second
            with self.assertRaises(ValueError):
                controls(bad, h)

    def test_invalid_budget_or_shape(self):
        step, h = steps()
        for s, limit in (
            (step[:1], h),
            (step[:, :, :3], h),
            (step, h[:-1]),
            (step, h * 0),
            (step, h / 2),
            (np.full_like(step, np.nan), h),
            (step, np.full_like(h, np.inf)),
        ):
            with self.assertRaises(ValueError):
                controls(s, limit)

    def test_fold_specific_reconstruction(self):
        raw, group, prior, source = synthetic()
        result = predict(raw, group, prior, source)
        self.assertEqual(result["scores"].shape, (2, 5, 64))
        np.testing.assert_array_equal(result["moves"][:, 0], source["step"])
        np.testing.assert_allclose(
            result["scores"][:, 0], prior["scores"][2, :, 2], atol=1e-12, rtol=0
        )
        for j, m, i in np.ndindex(2, 5, 64):
            move = result["moves"][j, m, i] @ prior["basis"][group[i]]
            true = raw["base"][i] + raw["pre"][i] @ move
            self.assertAlmostEqual(result["scores"][j, m, i], true, places=11)
        self.assertTrue(verify(raw, group, prior, source, result)["reproduced"])

    def test_tamper_and_wrong_original(self):
        args = synthetic()
        raw, group, prior, source = args
        result = predict(*args)
        for name in ("moves", "scores"):
            changed = result[name].copy()
            changed[1, 2, 11] += 0.1
            with self.assertRaises((AssertionError, ValueError, ArithmeticError)):
                verify(*args, {**result, name: changed})
        prior["scores"][2, 1, 2, 0] += 0.1
        with self.assertRaises((AssertionError, ValueError, ArithmeticError)):
            verify(raw, group, prior, source, result)

    def test_invalid_group_and_writer(self):
        raw, group, prior, source = synthetic()
        split = group.copy()
        split[[1, 3]] = split[[3, 1]]
        with self.assertRaises(ValueError):
            predict(raw, split, prior, source)
        with self.assertRaises(ValueError):
            predict(raw, group, {"basis": prior["basis"][:, :3]}, source)
        result = predict(raw, group, prior, source)
        prior["basis"][0, 0] *= 2
        with self.assertRaises((AssertionError, ValueError)):
            verify(raw, group, prior, source, result)
