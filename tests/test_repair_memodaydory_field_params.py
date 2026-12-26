"""Synthetic mixed batches for the out-of-scenario coefficient exporter."""

import unittest

import numpy as np
from rtm_repair_memodaydory_field_params import build


def _example():
    # Each original scenario appears in four different physical batches.
    layout = np.arange(32).reshape(4, 8).T[:, ::-1]
    physical = (layout.reshape(32, 1) * 2 + np.arange(2)).reshape(8, 8)
    x = np.sin(np.arange(52 * 64 * 5).reshape(52, 64, 5) ** 2 * 0.002).astype(
        np.float32
    )
    h = x[:, physical].transpose(1, 0, 2, 3)
    y = np.arange(64) ** 2 % 19 < 11
    margin = np.arange(64, dtype=float).reshape(8, 8)
    return (h, margin, layout, y[physical]), x.astype(float), y


def _norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _fit(x, y):
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (2.0 * y - 1.0))


class FieldParamsTest(unittest.TestCase):
    def test_primal_all_folds_and_nested_scales(self):
        args, x, y = _example()
        layout = args[2]
        p = build(*args)
        self.assertEqual(set(p), {"level", "trend", "late", "relation", "scales"})
        for name, width in (
            ("level", 5),
            ("trend", 5),
            ("relation", 10),
            ("late", 5),
            ("scales", 3),
        ):
            self.assertEqual(p[name].shape, (2, 8, 4, width))
            self.assertEqual(p[name].dtype, np.float64)
        for plan, (i, j, k) in enumerate(((28, 31, 33), (25, 28, 30))):
            level = _norm(x[j])
            trend = _norm(level - _norm(x[i]))
            first, second = level[::2], level[1::2]
            pair = np.column_stack((abs(first - second), first * second))
            for idx, (name, features, labels) in enumerate(
                (
                    ("level", level, y),
                    ("trend", trend, y),
                    ("relation", pair, y[::2] == y[1::2]),
                    ("late", _norm(x[k]), y),
                )
            ):
                groups = np.repeat(np.arange(8), len(features) // 8)
                for held in range(8):
                    rows = groups != held
                    w = _fit(features[rows], labels[rows])
                    positions = layout // 4 == held
                    np.testing.assert_allclose(
                        p[name][plan][positions],
                        np.tile(w, (4, 1)),
                        atol=1e-12,
                        rtol=1e-12,
                    )
                    if name != "late":
                        scores = []
                        for inner in range(8):
                            if inner != held:
                                keep = rows & (groups != inner)
                                scores.extend(
                                    features[groups == inner]
                                    @ _fit(features[keep], labels[keep])
                                )
                        rms = np.sqrt(np.mean(np.square(scores)))
                        np.testing.assert_allclose(
                            p["scales"][plan][positions][:, idx],
                            rms,
                            atol=1e-12,
                            rtol=1e-12,
                        )

    def test_held_scenario_across_batches_does_not_affect_params(self):
        (h, margin, layout, truth), _, _ = _example()
        before = build(h, margin, layout, truth)
        permuted = build(h, -margin, layout, truth.reshape(8, 4, 2))
        for k in before:
            np.testing.assert_array_equal(before[k], permuted[k])
        pairs = layout // 4 == 3
        self.assertEqual(len(np.unique(np.where(pairs)[0])), 4)
        rows = np.repeat(pairs, 2, axis=1)
        edited = h.copy()
        edited.transpose(0, 2, 1, 3)[rows] *= -1
        changed = truth.copy()
        changed[:, ::2] ^= pairs
        after = build(edited, margin, layout, changed)
        for k in before:
            np.testing.assert_array_equal(before[k][:, pairs], after[k][:, pairs])
            self.assertFalse(np.array_equal(before[k], after[k]))

    def test_reject_invalid_inputs(self):
        (h, m, layout, y), _, _ = _example()
        for args in (
            (h[:7], m, layout, y),
            (h[:, 1:], m, layout, y),
            (h, m * np.nan, layout, y),
            (h, m, layout * 0, y),
            (h, m, layout.astype(float), y),
            (h, m, layout, y.astype(int)),
        ):
            with self.assertRaises(ValueError):
                build(*args)
