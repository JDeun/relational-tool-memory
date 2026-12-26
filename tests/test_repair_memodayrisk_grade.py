"""Synthetic tests for worst-environment and mean-accuracy comparisons."""

import unittest

import numpy as np
from rtm_repair_memodayrisk_grade import grade


def _panel(n):
    target = (np.arange(n)[:, None] + np.arange(4)) % 4
    wrong = (target + 1) % 4
    choice = np.broadcast_to(wrong[None, :, :, None, None, None], (2, n, 4, 4, 2, 6))
    return choice.copy(), target


class TestRiskGrade(unittest.TestCase):
    def test_weights_and_separate_gates(self):
        choice, target = _panel(20)
        # Both positives on revoked forks versus both on the stable forks.
        choice[:, :, ::2, 0, 0, 0] = target[:, ::2]
        choice[:, :, :2, 0, 1, 0] = target[:, :2]
        # Disabled comparisons are outside the direct-control competition.
        choice[..., 5] = target[None, :, :, None, None]
        choice[1, :, :2, 0, 1, 4] = target[:, :2]
        z = grade(choice, target)
        self.assertEqual(z["wins"].shape, choice.shape)
        self.assertEqual(z["wins"].dtype, bool)
        self.assertEqual(z["counts"].shape, (2, 4, 4, 2, 6))
        self.assertEqual(z["worst"].shape, (2, 4, 2, 6))
        np.testing.assert_array_equal(z["counts"][0, :, 0, 0, 0], [20, 0, 20, 0])
        np.testing.assert_allclose(z["rate"][0, :, 0, 0, 0], [0.9, 0.5, 0.5, 0.1])
        np.testing.assert_allclose(z["rate"][0, :, 0, 1, 0], 0.5)
        np.testing.assert_allclose(z["delta"], [[0.4, 0, 0.5, 0.5], [0.4, 0, 0, 0]])
        np.testing.assert_array_equal(z["robust"], [True, True])
        np.testing.assert_array_equal(z["internal"], [True, False])

    def test_average_regression_blocks_only_robustness(self):
        choice, target = _panel(100)
        choice[:, :, ::2, 0, 0, 0] = target[:, ::2]
        choice[:, :20, 3, 0, 0, 0] = target[:20, 3]
        choice[:, :, :2, 0, 1, 0] = target[:, :2]
        z = grade(choice, target)
        self.assertTrue((z["interval"][:, 0, 0] > 0).all())
        np.testing.assert_allclose(z["delta"][:, 1], -0.05)
        np.testing.assert_array_equal(z["robust"], False)
        np.testing.assert_array_equal(z["internal"], True)

    def test_environment_and_rival_reselection(self):
        choice, target = _panel(12)
        # The candidate succeeds on opposite retention conditions in each
        # half. Rival 1 succeeds throughout the first half, rival 2 the rest.
        choice[:, :6, ::2, 0, 1, 0] = target[:6, ::2]
        choice[:, 6:, 1::2, 0, 1, 0] = target[6:, 1::2]
        choice[:, :6, :, 0, 1, 1] = target[:6]
        choice[:, 6:, :, 0, 1, 2] = target[6:]
        # A different planner reaches a fixed floor of 55%.
        choice[:, :, :3, 3, 0, 3] = target[:, :3]
        z = grade(choice, target)
        np.testing.assert_allclose(z["delta"], [[0.5, 0.5, 0, -0.05]] * 2)
        draws = np.random.default_rng(844404).integers(12, size=(4096, 12))
        fraction = (draws < 6).mean(axis=1)
        floor = 0.1 + 0.8 * np.minimum(fraction, 1 - fraction)
        local = np.maximum(fraction, 1 - fraction)
        samples = np.column_stack(
            (
                floor,
                np.full(len(draws), 0.5),
                floor - local,
                floor - np.maximum(local, 0.55),
            )
        )
        limits = np.percentile(samples, [2.5, 97.5], axis=0).T
        np.testing.assert_allclose(z["interval"], [limits, limits], atol=1e-14)

    def test_reject_invalid_inputs(self):
        choice, target = _panel(3)
        for inputs in (
            (choice[:, :-1], target),
            (choice, target[:, :3]),
            (choice[:, :0], target[:0]),
            (choice.astype(float), target),
            (choice, target - 1),
            (choice + 4, target),
        ):
            with self.assertRaises(ValueError):
                grade(*inputs)


if __name__ == "__main__":
    unittest.main()
