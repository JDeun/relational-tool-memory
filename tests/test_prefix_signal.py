"""Synthetic comparisons of directional attention, score transfer and calibration."""

import unittest

import numpy as np
import rtm_prefix_blend as blend
import rtm_prefix_signal as signal


class PrefixBlend(unittest.TestCase):
    def test_grid_and_rms_use_only_development(self):
        rng = np.random.default_rng(5876)
        y = np.tile([1, 1, 0, 0], 16)
        base = rng.normal(size=112)
        x = rng.normal(size=112) / 8
        x[:64] -= (2 * y - 1) / 5
        result = blend.fit(base, x)
        rms = np.array([np.linalg.norm(v[:64]) / 8 for v in (base, x)])
        ratio = rms[0] / rms[1]
        np.testing.assert_allclose(result["rms"], rms)
        self.assertAlmostEqual(result["ratio"], ratio)

        betas = np.array([0, 0.25, -0.25, 0.5, -0.5, 1, -1, 2, -2])
        grid = np.array([0, 0.25, 0.5, 1, 2, 4, 8])
        z = base + betas[:, None] * ratio * x
        p = (1 + np.tanh(z[:, None, :] * grid[None, :, None] / 2)) / 2
        brier = np.mean((p[:, :, :64] - y) ** 2, axis=-1)
        row, col = np.unravel_index(brier.argmin(), brier.shape)
        self.assertLess(betas[row], 0)
        np.testing.assert_allclose(result["loss"], brier, atol=1e-14)
        self.assertEqual(result["beta"], betas[row])
        self.assertEqual(result["scale"], grid[col])
        np.testing.assert_allclose(result["score"], z[row])
        held = p[row, col, 64:]
        np.testing.assert_allclose(result["prob"], [held, 1 - held], atol=1e-14)

        base[64:] += 100
        x[64:] -= 20
        changed = blend.fit(base, x)
        for key in ("rms", "ratio", "beta", "loss", "scale"):
            np.testing.assert_array_equal(changed[key], result[key])
        self.assertGreater(abs(changed["prob"] - result["prob"]).max(), 0.5)

    def test_ties_zero_signal_and_zero_base(self):
        zeros, ones = np.zeros(112), np.ones(112)
        for base, x in ((zeros, zeros), (ones, zeros), (zeros, ones), (ones, ones)):
            result = blend.fit(base, x)
            self.assertEqual(result["ratio"], float(base[0] and x[0]))
            self.assertEqual(result["beta"], 0)
            self.assertEqual(result["scale"], 0)
            np.testing.assert_array_equal(result["score"], base)
            np.testing.assert_array_equal(result["prob"], 0.5)
        x = zeros.copy()
        x[64:] = 1
        base = np.tile([1.0, 1.0, -1.0, -1.0], 28)
        result = blend.fit(base, x)
        self.assertEqual(result["ratio"], 0)
        self.assertEqual(result["scale"], 8)
        np.testing.assert_array_equal(result["score"], base)

    def test_margin_uses_only_active_tokens_in_each_orientation(self):
        order = blend.plan.data.old.orders()[1]
        counts = 2 + np.arange(224) % 5
        lengths = counts + 1 + np.arange(224) % 3
        gap = np.linspace(-0.5, 0.5, 112)
        offset = np.linspace(0.2, -0.1, 112)
        for direction in (1, -1):
            means = offset[:, None] + direction * gap[:, None] * [1, -1]
            chunks = []
            for i, n, total in zip(order, counts, lengths, strict=True):
                active = means.flat[i] + np.linspace(-0.2, 0.2, n)
                chunks.append(np.pad(active, (0, total - n)))
            raw = {
                "lengths": lengths,
                "counts": np.column_stack((counts, lengths - counts)),
                "margins": np.concatenate(chunks),
            }
            np.testing.assert_allclose(blend.read_margin(raw), direction * gap)
            raw["margins"][counts[0]] = 1e-8
            with self.assertRaises(ValueError):
                blend.read_margin(raw)


class PrefixSignal(unittest.TestCase):
    def test_strict_flips_ties_and_direction(self):
        # Two corrections, two regressions, then four transitions to/from a tie.
        y = np.tile([1, 0], 24).astype(np.uint8)
        scores = np.zeros((3, 48))
        scores[:, :8] = [
            [2, -2, -1, 1, 0, 0, 1, -1],
            [-1, 1, 3, -3, -1, -1, 0, 0],
            [-2, 2, -1, -1, 0, 0, -1, 1],
        ]
        margin = np.zeros(48)
        margin[:8] = [0.5, -0.5, 0.25, 0, 0, 0, -0.25, -0.25]
        result = signal.measure(scores, margin, y)
        items = dict(zip(signal.COLUMNS, result["items"], strict=True))
        np.testing.assert_array_equal(result["counts"], [2, 2])
        np.testing.assert_array_equal(result["ties"], [43, 42, 42, 42, 43])
        np.testing.assert_array_equal(np.flatnonzero(items["corrected"]), [0, 1])
        np.testing.assert_array_equal(np.flatnonzero(items["damaged"]), [2, 3])
        np.testing.assert_array_equal(result["odd"][:8], [2, -2, 0, 1, 0, 0, 1, -1])
        expected = {
            "retrieval": [1, 1, 1, 0.5, 0.5, 0.5, 0, 1],
            "active": [1, 1, 0, 0, 0.5, 0.5, 1, 1],
            "direct": [0, 0, 1, 1, 0, 1, 0.5, 0.5],
            "swapped": [0, 0, 0, 1, 0.5, 0.5, 0, 0],
            "transmission": [1, 1, 0.5, 0.5, 0.5, 0.5, 0, 1],
            "alignedShift": [1, 1, 0.5, 0, 0.5, 0.5, 1, 1],
            "absChange": [3, 3, 4, 4, 1, 1, 1, 1],
            "absOdd": [2, 2, 0, 1, 0, 0, 1, 1],
            "absAttention": abs(margin[:8]),
        }
        for name, values in expected.items():
            np.testing.assert_array_equal(items[name][:8], values, err_msg=name)
        reversed_labels = signal.measure(scores, margin, 1 - y)
        flipped = dict(zip(signal.COLUMNS, reversed_labels["items"], strict=True))
        np.testing.assert_array_equal(flipped["corrected"], items["damaged"])
        np.testing.assert_array_equal(flipped["damaged"], items["corrected"])
        np.testing.assert_array_equal(flipped["transmission"], items["transmission"])

    def test_standard_error_groups_four_questions_per_tool(self):
        scores = np.zeros((3, 48))
        scores[0, 12:16] = [1, 2, 3, 6]
        result = signal.measure(scores, np.zeros(48), np.ones(48))
        self.assertEqual(result["tool"].shape, (len(signal.COLUMNS), 12))
        # One tool has mean absolute change 3, all eleven others have 0.
        col = signal.COLUMNS.index("absChange")
        np.testing.assert_array_equal(result["tool"][col], 3 * (np.arange(12) == 3))
        self.assertAlmostEqual(result["mean"][col], 0.25)
        self.assertAlmostEqual(result["se"][col], 0.25)
        col = signal.COLUMNS.index("retrieval")
        self.assertEqual(result["mean"][col], 0.5)
        self.assertEqual(result["se"][col], 0)
