"""Synthetic refinement controls with an explicit joined-feature reference."""

import unittest

import numpy as np
from rtm_repair_memodayloopfit_audit import refine


def sample():
    rng = np.random.default_rng(193)
    width, rank = 7, 3

    def draw(*shape):
        return rng.normal(0, 0.45, shape).astype(np.float32)

    fit = {
        "encode.weight": draw(3, rank, 2 * width + 2),
        "encode.bias": draw(3, rank),
        "gate.weight": draw(3, width, rank),
        "gate.bias": draw(3, width),
        "update.weight": draw(3, width, rank),
    }
    return draw(2, 4, width), draw(2, 4, width), fit


def reference(x, initial, fit, arm, mode):
    x, initial = x.astype(float), initial.astype(float)
    params = {k: v[arm].astype(float) for k, v in fit.items()}
    budget = {"one": 1, "two": 2}.get(mode, 3)
    state = initial
    outputs = []
    for step in range(2, budget + 1):
        before = initial if mode == "independent" else state
        source = initial if mode == "reset" else before
        features = np.r_[x, source - x, step / budget, budget / 4]
        h = np.tanh(params["encode.weight"] @ features + params["encode.bias"])
        proposal = initial + params["update.weight"] @ h
        logits = params["gate.weight"] @ h + params["gate.bias"]
        weight = 0.5 if mode == "half" else 1 / (1 + np.exp(-logits))
        state = (1 - weight) * before + weight * proposal
        outputs.append(state)
    return (outputs[0] + outputs[1]) / 2 if mode == "independent" else state


class RefinementAudit(unittest.TestCase):
    def test_all_modes(self):
        x, first, fit = sample()
        for arm in range(3):
            for mode in ("one", "two", "three", "half", "independent", "reset"):
                with self.subTest(arm=arm, mode=mode):
                    observed = refine(x, first, fit, arm, mode)
                    expected = np.empty(x.shape, float)
                    for i in np.ndindex(x.shape[:-1]):
                        expected[i] = reference(x[i], first[i], fit, arm, mode)
                    self.assertEqual(observed.dtype, np.float64)
                    np.testing.assert_allclose(observed, expected, rtol=0, atol=5e-15)

    def test_zero_initialization_and_extreme_gate(self):
        x, first, fit = sample()
        fit["update.weight"][0].fill(0)
        fit["gate.bias"][1].fill(-1000)
        fit["gate.bias"][2].fill(1000)
        with np.errstate(over="raise"):
            for i in (0, 1):
                np.testing.assert_array_equal(refine(x, first, fit, i, "three"), first)
            self.assertTrue(np.isfinite(refine(x, first, fit, 2, "three")).all())

    def test_invalid_shapes_and_values(self):
        x, first, fit = sample()
        for key, value in fit.items():
            for bad in (value[:2], np.full_like(value, np.nan)):
                with self.assertRaises(ValueError):
                    refine(x, first, {**fit, key: bad}, 0, "two")
        for args in (
            (x, first[0], fit, 0, "one"),
            (x, np.full_like(first, np.inf), fit, 0, "half"),
            (x, first, fit, 3, "three"),
            (x, first, fit, False, "one"),
            (x, first, fit, 1, "four"),
        ):
            with self.assertRaises(ValueError):
                refine(*args)
