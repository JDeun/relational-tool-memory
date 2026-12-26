"""R7767. Synthetic scale boxes, asymmetric kernels and tied margins."""

import sys
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import rtm_repair_memogainrange_verify as audit


def _fixture():
    # Model 0 always predicts the right raw parity. Model 1 always reverses
    # that answer. The first kernel negates both choices, the second is unused.
    world = np.array([1, -1, -1, 1])
    pair = np.tile([1, 1, -1, -1, -1, -1, 1, 1], 128)
    rev = np.tile([1, -1], 512)
    raw = []
    kernels = np.ones((2, 2, 3, 3))
    grid = np.empty((2, 4, 1024, 2, 2))
    for m in range(2):
        factor = 1 - 2 * m
        sign = factor * np.outer(world, pair)
        signal = np.ones((4, 3, 1024, 2, 3), np.float32)
        signal[:, 0] = 0
        signal[:, 0, :, 0, 2] = 1 / 8
        signal[:, 0, :, 1, 1] = sign / 4
        raw.append({"contextSignal": signal})
        kernels[m, 0, 2, 1] = coeff = -(m + 1)
        raw_limits = np.array([1 / 128, 9 / 128])
        smooth_limits = coeff * np.tanh([1, 3]) * np.tanh([2, 6]) / 4
        signed = (sign * rev)[..., None, None] * [raw_limits, smooth_limits]
        grid[m] = np.sort(signed, axis=-1)
    z = {"grid": grid, "bounds": grid + [-1e-13, 1e-13]}
    rates = np.eye(2)
    return (
        raw,
        {"kernel": kernels},
        z,
        {
            "fixed": np.ones((2, 2)),
            "upper": rates,
            "oracle": rates.copy(),
        },
    )


class GainRangeTest(unittest.TestCase):
    def test_report_uses_only_pinned_synthetic_tables(self):
        raw, ref, z, y = _fixture()
        records = {
            (7754, "one"): raw[0],
            (7755, "two"): raw[1],
            (7756, "policy"): ref,
            (7765, "policy"): z,
            (7766, "score"): y,
        }
        pins = {n: f"synthetic-{n}" for n, _ in records}

        def load(path, pin):
            self.assertEqual(pin, pins[path[0]])
            return records[path]

        io = SimpleNamespace(load=load, save=Mock())
        policy = SimpleNamespace(
            io=io, REG="reg", PINS=pins, file=lambda n, name: (n, name)
        )
        source = SimpleNamespace(MODELS=("one", "two"), file=policy.file)
        with patch.dict(
            sys.modules,
            rtm_repair_memogainrange_policy=policy,
            rtm_repair_memoresidual_data=source,
        ):
            metadata, result = audit.report(save=True)
        self.assertEqual(metadata["run"], 7767)
        self.assertEqual(metadata["sources"], list(pins.values()))
        io.save.assert_called_once_with((7767, "verify"), metadata, result)
        np.testing.assert_array_equal(result["upper"], np.eye(2))

    def test_analytic_interval_against_all_sixty_four_vertices(self):
        rng = np.random.default_rng(776701)
        ev = rng.normal(size=(2, 5, 2, 3)) / 10
        kernel = rng.normal(size=(3, 3))
        rev = np.array([0, 1, 0, 1, 0])
        bounds, grid = audit._limits(ev, kernel, rev)
        for independent, observed in ((True, bounds), (False, grid)):
            settings = (
                product((0.5, 1.5), repeat=6)
                if independent
                else product((0.5, 1, 1.5), repeat=3)
            )
            scores = []
            for scale in settings:
                scaled = ev * np.array(scale).reshape(-1, 3)
                left, right = scaled[..., 0, :], scaled[..., 1, :]
                a, b = np.tanh(16 * left) / 2, np.tanh(16 * right) / 2
                plain = left.sum(-1) * right.sum(-1)
                smooth = np.einsum("...i,ij,...j->...", a, kernel, b)
                scores.append(np.stack((plain, smooth), -1) * (1 - 2 * rev[:, None]))
            expected = np.stack((np.min(scores, axis=0), np.max(scores, axis=0)), -1)
            if independent:
                expected += [-1e-13, 1e-13]
            np.testing.assert_allclose(observed, expected, atol=1e-15, rtol=0)

    def test_relaxation_can_flip_a_nonnegative_square(self):
        e = np.zeros((1, 2, 2, 3))
        e[0, 0] = [1, -1, 0]
        e[0, 1, 1] = [3, -1, 2]
        bounds, grid = audit._limits(e, np.eye(3), np.zeros(2))
        np.testing.assert_array_equal(grid[0, 0, 0], [0, 1])
        np.testing.assert_array_equal(bounds[0, 0, 0], [-1 - 1e-13, 1 + 1e-13])
        np.testing.assert_array_equal(grid[0, 1], 0)
        np.testing.assert_array_equal(bounds[0, 1], [[-1e-13, 1e-13]] * 2)
        fixed, upper = audit._credit(bounds, np.array([[-1, 1]]))
        _, oracle = audit._credit(grid, np.array([[-1, 1]]))
        self.assertEqual(fixed[0], 0.5)
        self.assertEqual(upper[0], 0.75)
        self.assertEqual(oracle[0], 0.5)

    def test_epsilon_ties_count_as_a_distinct_choice(self):
        edge = np.nextafter(1e-12, np.inf)
        intervals = np.array(
            [
                [
                    [[-1e-12, 1e-12]],
                    [[1e-12, edge]],
                    [[-edge, -1e-12]],
                    [[-edge, edge]],
                ]
            ]
        )
        fixed, best = audit._credit(intervals, np.array([[1, -1, -1, 1]]))
        self.assertEqual(fixed[0], 0.25)
        self.assertEqual(best[0], 0.75)

    def test_full_display_mapping_and_rejection(self):
        raw, ref, z, y = _fixture()
        result = audit.verify(raw, ref, z, y)
        for key in y:
            np.testing.assert_array_equal(result[key], y[key])
        with self.assertRaisesRegex(AssertionError, "oracle"):
            audit.verify(raw, ref, z, dict(y, oracle=np.ones((2, 2))))
        with self.assertRaisesRegex(AssertionError, "bounds"):
            audit.verify(raw, ref, dict(z, bounds=z["grid"]), y)
        z["grid"][1, 0, 5, 0, 1] += 1e-6
        with self.assertRaisesRegex(AssertionError, "grid"):
            audit.verify(raw, ref, z, y)
        raw[0]["contextSignal"][1, 0, 2, 1, 2] = np.nan
        with self.assertRaises(ValueError):
            audit.verify(raw, ref, z, y)


if __name__ == "__main__":
    unittest.main()
