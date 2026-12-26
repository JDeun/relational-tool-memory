"""Time direction, candidate rotation and loss aggregation for blind repair."""

import unittest

import numpy as np
import rtm_carry_online_budget_binding_outcome as outcome
import torch


class TestBindingOutcome(unittest.TestCase):
    def test_correct_candidate_can_be_in_any_position(self):
        d = torch.tensor([0.0, 0.0, 30.0], dtype=torch.double)[
            :, None, None, None
        ].expand(-1, 2, 1, 1)
        vote = outcome.choices(d, d, 1.0)
        np.testing.assert_array_equal(vote, np.full((3, 2, 1, 1), 2))
        # No independent support always keeps the received order.
        kept = outcome.choices(d, torch.zeros_like(d), 1.0)
        np.testing.assert_array_equal(kept[:, 0, 0, 0], np.arange(3))

    def test_never_changes_the_past(self):
        rows = np.array([[[[0.4, 0.6, 0.6]]], [[[0.5, 0.7, 0.4]]], [[[0.4, 0.4, 0.8]]]])
        picks = np.array([[[1]], [[2]]])
        for late, expected in (
            ([0, 0, 1], [0.5, 0.7, 0.8]),
            ([0, 0, 0], [0.5, 0.7, 0.4]),
        ):
            got = outcome.select(rows, picks, np.array(late, dtype=bool))
            np.testing.assert_array_equal(got.ravel(), expected)

    def test_expected_loss_not_loss_of_mean(self):
        raw = np.zeros((3, 3, 1, 1, 1))
        raw[1:, :2] = 1.0
        own = np.zeros((3, 2, 1, 1), dtype=int)
        keep = np.broadcast_to(np.arange(3)[:, None, None, None], own.shape)
        _, delta = outcome.evaluate(
            np.zeros((1, 1, 1)), 0.0, 0.0, raw, False, keep, [own, keep]
        )
        np.testing.assert_allclose(
            delta.ravel(), [0.1, 0.0, 0.1, 0.1, 0.0, 0.1, 0.0, 0.0], atol=1e-14
        )

    def test_future_read_not_in_first_score(self):
        scores = torch.arange(9).reshape(3, 3).double()
        idx = np.array([[[0]], [[1]]])
        first = outcome.stage_scores(scores, idx)
        scores[:, 1] += 500.0
        second = outcome.stage_scores(scores, idx)
        torch.testing.assert_close(first[:, 0], second[:, 0])
        self.assertTrue((first[:, 1] != second[:, 1]).all())
