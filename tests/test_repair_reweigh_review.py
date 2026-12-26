"""Synthetic checks for the two-sign confidence audit."""

import unittest

import numpy as np
from rtm_repair_reweigh_review import route


class ReweighReview(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((17, 4, 2, 2, 2, 16), dtype=np.int8)
        self.prob = np.full((*self.state.shape, 4), 0.25)

    def test_all_sign_combinations_and_controls(self):
        signs = [(1, 1), (-1, -1), (-1, 1), (1, -1)]
        for k, (a, b) in enumerate(signs):
            self.state[:, k] = k
            self.prob[:, k, ..., :4, :] = np.eye(4)
        confidence, use, stages = route(self.prob, self.state)
        self.assertEqual(confidence.shape, (*self.state.shape, 2))
        self.assertEqual(confidence.dtype.kind, "f")
        self.assertEqual(use.shape, self.state.shape)
        self.assertEqual(stages.shape, (*self.state.shape, 6))
        self.assertIn(use.dtype.kind, "iu")
        self.assertIn(stages.dtype.kind, "iu")
        for k, (a, b) in enumerate(signs):
            left, right = (9 if a == 1 else 10), (11 if b == 1 else 12)
            for j, (x, y) in enumerate(signs):
                expected = [a == x, b == y]
                self.assertTrue((confidence[:, k, ..., j, :] == expected).all())
                if all(expected):
                    decision, own, swap, ablate = 1, 5 + k, 5 + k, 5 + k
                elif expected[0]:
                    decision, own, swap, ablate = 2, left, right, 0
                elif expected[1]:
                    decision, own, swap, ablate = 3, right, left, 0
                else:
                    decision, own, swap, ablate = 0, 0, 0, 0
                self.assertTrue((use[:, k, ..., j] == decision).all())
                self.assertTrue(
                    (
                        stages[:, k, ..., j, :] == [own, 0, 1 + k, 5 + k, swap, ablate]
                    ).all()
                )

    def test_thresholds_and_off_priority(self):
        for slot, (high, low) in enumerate(
            (
                (0.6 - 2e-12, 0.1),
                (0.6 - 0.5e-12, 0.1),
                (0.9, 0.75),
                (0.9, 0.75 - 2e-12),
                (0.8, 0.65),
                (0.8, 0.65 + 2e-12),
                (0.6, 0.6),
            )
        ):
            self.prob[..., slot, :] = [low, 1 - high, 0, high - low]
        _, use, _ = route(self.prob, self.state)
        self.assertTrue((use[..., :7] == [0, 2, 1, 2, 2, 1, 1]).all())
        _, swapped, _ = route(self.prob[..., [0, 1, 3, 2]], self.state)
        self.assertTrue((swapped[..., :7] == [0, 3, 1, 3, 3, 1, 1]).all())

    def test_joint_mass_is_not_marginal_confidence(self):
        self.prob[:] = [0.1, 0.2, 0.3, 0.4]
        self.state[..., :4] = np.arange(4)
        confidence, _, _ = route(self.prob, self.state)
        np.testing.assert_allclose(
            confidence[0, 0, 0, 0, 0, :4],
            [[0.5, 0.4], [0.5, 0.6], [0.5, 0.4], [0.5, 0.6]],
        )

    def test_invalid_evidence(self):
        for prob, state in (
            (self.prob[..., :3], self.state),
            (self.prob, self.state.astype(float)),
            (self.prob, self.state[..., 0]),
            (self.prob, self.state + 4),
            (self.prob * np.nan, self.state),
            (self.prob * 0.5, self.state),
            (self.prob + [0.5, 0, -0.5, 0], self.state),
        ):
            with self.assertRaises(ValueError):
                route(prob, state)
