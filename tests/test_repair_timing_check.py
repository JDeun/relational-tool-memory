"""Synthetic budget, state and time checks for four-request timing policies."""

import unittest

import numpy as np
from rtm_repair_timing_check import flow


def fixture():
    rng = np.random.default_rng(6240)
    kernel = rng.random((3, 2, 4, 2, 3, 2, 3))
    kernel[:, :, :3, 0, :, 1] = 0
    kernel[:, :, 3, :, :, 0] = 0
    kernel /= kernel.sum(axis=(-2, -1), keepdims=True)
    return kernel, rng.integers(2, size=(2, 64, 3))


class RepairTimingCheckTest(unittest.TestCase):
    def test_against_explicit_conditional_sum(self):
        kernel, worlds = fixture()
        before, after = flow(kernel, worlds)
        self.assertEqual(before.shape, (2, 64, 3, 2, 3))
        self.assertEqual(after.shape, (2, 3, 2, 3))
        for s, tool in np.ndindex(2, 3):
            state = np.zeros((2, 3))
            state[1, 1] = 1
            for t in range(64):
                np.testing.assert_allclose(
                    before[s, t, tool], state, rtol=0, atol=1e-14
                )
                step = kernel[tool, worlds[s, t, tool], t % 4]
                state = sum(state[a, i] * step[a, i] for a, i in np.ndindex(2, 3))
            np.testing.assert_allclose(after[s, tool], state, rtol=0, atol=1e-14)
        for pop in (before, after):
            np.testing.assert_allclose(pop.sum((-2, -1)), 1, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(before[:, ::4, :, 0], 0)
        np.testing.assert_array_equal(after[:, :, 0], 0)

    def test_per_tool_availability_timeline(self):
        # Tool j uses its inspection at position j. A single state suffices.
        kernel = np.zeros((3, 2, 4, 2, 1, 2, 1))
        for tool, phase, available in np.ndindex(3, 4, 2):
            new = int(phase == 3 or (available and phase != tool))
            kernel[tool, :, phase, available, 0, new, 0] = 1
        before, after = flow(kernel, np.zeros((1, 64, 3), dtype=bool))
        expected = np.tile([[1, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]], (16, 1))
        np.testing.assert_array_equal(before[0, :, :, 1, 0], expected)
        np.testing.assert_array_equal(after[:, :, 1, 0], 1)

    def test_unrelated_and_future_directions_are_invisible(self):
        kernel, worlds = fixture()
        changed = worlds.copy()
        changed[1, 18:, 2] ^= 1
        a, b = flow(kernel, worlds)
        c, d = flow(kernel, changed)
        np.testing.assert_array_equal(a[0], c[0])
        np.testing.assert_array_equal(b[0], d[0])
        np.testing.assert_array_equal(a[1, :19], c[1, :19])
        np.testing.assert_array_equal(a[:, :, :2], c[:, :, :2])
        np.testing.assert_array_equal(b[:, :2], d[:, :2])
        self.assertFalse(np.allclose(a[1, 19, 2], c[1, 19, 2]))

    def test_reject_reset_too_early_or_missing_at_end(self):
        kernel, worlds = fixture()
        for phase in range(4):
            bad = kernel.copy()
            # Swap availability axes for one transition, preserving its row mass.
            bad[2, 0, phase, 0, 1] = kernel[2, 0, phase, 0, 1, ::-1]
            with self.subTest(phase=phase), self.assertRaisesRegex(ValueError, "reset"):
                flow(bad, worlds)

    def test_invalid_input(self):
        k, w = fixture()
        for kernel, worlds in (
            (k[0], w),
            (k[..., :2], w),
            (k[:, :, :, :, :2, :, :2], w),
            (k * 0.99, w),
            (k * np.nan, w),
            (k, w[:0]),
            (k, w[:, 1:]),
            (k, w + 1),
            (k, w.astype(float)),
        ):
            with self.assertRaises(ValueError):
                flow(kernel, worlds)
        k[1, 1, 2, 1, 1] = [[-0.1, 0.2, 0.3], [0.2, 0.2, 0.2]]
        with self.assertRaises(ValueError):
            flow(k, w)
