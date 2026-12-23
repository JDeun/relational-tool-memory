"""Synthetic wording and symbol contrasts with no archived examples."""

import unittest

import numpy as np
import rtm_repair_memodayfactor_verify as verify


def pairs():
    train = np.tile([7, 6], (64, 16, 1))
    options = np.array([(a, b) for a in range(8) for b in range(8) if a != b])
    policy, order = np.indices((64, 4))
    return train, options[2 * (policy % 8) + order // 2]


def states(offers):
    direction = np.eye(8)[offers[..., 0]] - np.eye(8)[offers[..., 1]]
    return np.stack([direction * k for k in (0, 1, -1, -1, 1, -1, 1)], axis=1)


class FactorTest(unittest.TestCase):
    def test_repeated_template_and_source_order(self):
        train, future = pairs()
        counts = verify.coverage(train, future)
        np.testing.assert_array_equal(counts[0], 1)
        np.testing.assert_array_equal(counts[1], 16)
        for position in ((0, 2), (4, 0), (2, 1)):
            copy = future.copy()
            copy[position] = future[0, 0]
            with self.assertRaisesRegex(ValueError, "Repeated"):
                verify.coverage(train, copy)
        train[4, 12] = future[0, 0]
        with self.assertRaisesRegex(ValueError, "trained"):
            verify.coverage(train, future)

    def test_source_arms_and_arithmetic_by_wording(self):
        train, future = pairs()
        means = np.zeros((3, 8))
        weights = np.stack([np.zeros((8, 8)), np.eye(8), np.eye(8)])
        np.testing.assert_array_equal(
            verify.train_counts(states(train)[:, :5], train, means, weights),
            [0, 1024, 0],
        )
        hidden = states(future)
        scores = hidden.copy()
        scores[:, 1:3] = 0
        pred, native, contrast = verify.decode(hidden, scores, future, means, weights)
        np.testing.assert_array_equal(native[:, 1], future.min(-1))
        np.testing.assert_array_equal(pred[:, 1], future[..., 0])
        np.testing.assert_array_equal(contrast[:, 1, 1], future[..., 0])
        choice = np.zeros(64, dtype=np.int64)
        p = np.arange(64)
        for cell in range(4):
            answer = (
                (p % 8 + 3 * (p // 8)) if cell < 2 else (5 * (p % 8) + p // 8)
            ) % 8
            math = np.zeros((64, 7, 8))
            math[p, 1, answer] = 1
            args = (cell, pred, native, contrast, future, choice, future[..., 0], math)
            out = verify.outcomes(*args, answer)
            np.testing.assert_array_equal(out["arithmeticHits"], [8, 64, 8])
            np.testing.assert_array_equal(out["joint"], [0, 256, 0, 0, 0, 0, 0, 0])
            self.assertTrue(out["passed"])
            with self.assertRaises(AssertionError):
                verify.outcomes(*args, (answer + 1) % 8)

    def test_loss_sign_groups_and_boundaries(self):
        groups = np.zeros((4, 2, 8, 4), dtype=np.int64)
        groups[0, :, 1] = 40
        groups[1, :, 1] = [23, 24, 26, 20]
        groups[2, 0, 1] = 20
        groups[2, 1, 1] = [15, 19, 26, 20]
        groups[3, :, 1] = 19
        train = np.array([[0, 845, 0], [0, 844, 0]])
        result = verify.effects(groups.sum(-1), groups, train)
        np.testing.assert_array_equal(result["hypothesis"], [True, False])
        np.testing.assert_array_equal(result["trainFail"], [True, False])
        np.testing.assert_array_equal(
            result["effects"][0, 1] * 256, [35.5, 48.5, 13, 63]
        )
        np.testing.assert_array_equal(
            result["conditional"][0, 1] * 256, [67, 4, 80, 17]
        )
        groups[1, 0, 1, 0] -= 1
        self.assertFalse(
            verify.effects(groups.sum(-1), groups, train)["hypothesis"].any()
        )


if __name__ == "__main__":
    unittest.main()
