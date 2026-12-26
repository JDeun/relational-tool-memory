"""Small synthetic checks for paired centering and single-probe replay."""

import unittest
from itertools import product

import numpy as np
import torch
from rtm_repair_center_calibrate import linear
from rtm_repair_center_run import offset
from rtm_repair_center_score import criteria, replay


class TestCenter(unittest.TestCase):
    def test_equal_orders_cancel(self):
        anchor = torch.ones(5, 2, 2, 2, 4)
        x = torch.randn(5, 2, 4)
        self.assertTrue(torch.equal(offset(anchor, x), torch.zeros_like(x)))

    def test_opposite_signs_with_position_specific_bound(self):
        anchor = torch.zeros(2, 2, 2, 2, 2)
        anchor[..., 0, 0] = 4
        residual = torch.tensor([[[1.0, 0], [0.0, 2]], [[30.0, 0], [0.0, 0]]])
        shift = offset(anchor, residual)
        torch.testing.assert_close(
            shift, torch.tensor([[[-0.1, 0], [0.2, 0]], [[-2.0, 0], [0.0, 0]]])
        )
        torch.testing.assert_close(offset(anchor.flip(-2), residual), -shift)

    def test_linear_control_handles_constant_features(self):
        features = np.full((6, 4), 2.0)
        _, sd, w = linear(features, np.array([1, 1, 0, 1, 1, 0]))
        self.assertTrue((sd > 0).all())
        np.testing.assert_allclose(w, [np.log(2), 0, 0, 0, 0], atol=1e-12)

    def test_replay_depends_on_unseen_output(self):
        links = np.array(list(product([0, 1], repeat=2)))
        book = np.tile(np.array([["x", "a"], ["x", "b"]]), (6, 2, 1, 1))
        receipts = np.stack([book[:, j, links[:, j]] for j in range(2)], axis=1)
        valid = replay(links, book, receipts, book)
        self.assertTrue(valid[0, 0, 0, 2])
        self.assertFalse(valid[0, 1, 0, 2])
        receipts[0, 0, 0, 1] = "z"
        with self.assertRaises(ValueError):
            replay(links, book, receipts, book)

    def test_local_damage_disqualifies_aggregate_win(self):
        hit = np.array([[[32, 30, 30, 30]]])
        avg = np.array([[[0.77, 0.75, 0.7, 0.75]]])
        local = np.tile(avg[..., None], (1, 1, 1, 6))
        self.assertTrue(criteria(hit, avg, local)[2].all())
        local[0, 0, 3, 0] = 0.8
        _, passed, unique = criteria(hit, avg, local)
        self.assertTrue(passed.all())
        self.assertFalse(unique.any())
        local[0, 0, 1, 1] = 0.81
        self.assertFalse(criteria(hit, avg, local)[1].any())
