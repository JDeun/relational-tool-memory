import unittest

import numpy as np
from rtm_repair_memodayprobepriority_verify import (
    contexts,
    cost,
    intervals,
    masks,
    priority,
    replay,
)
from rtm_repair_memodaytwinnative_score import contrasts


class ProbePriority(unittest.TestCase):
    def test_priority_signs(self):
        scores = np.zeros((2, 26, 3, 16, 16))
        scores[1, 5, 0, 2, :3] = [1, -1, 0]
        scores[1, 5, 2, 2, :3] = [0, 0, 2]
        scores[:, 4, 2] = 1
        prob = np.zeros((2, 16, 16))
        prob[1, 2, :3] = [0.25, 0.9, 0.125]
        expected = np.zeros((2, 16))
        expected[1, 2] = 0.375
        np.testing.assert_array_equal(priority(prob, scores), expected)

    def test_routes_and_pairing(self):
        old = np.ones((1, 32), np.int8)
        old[0, 16:] = -1
        prob = np.full((1, 2, 2, 4, 3, 32), 0.5)
        prob[..., 1, :] = 0.25
        prob[..., 2, :] = 0.75
        ticks = replay(old, prob)
        np.testing.assert_array_equal(ticks[..., 0, 0].ravel(), np.repeat([4, 8, 0], 4))
        np.testing.assert_array_equal(
            ticks[..., 0, 16].ravel(), np.repeat([4, 0, 8], 4)
        )
        truth = np.broadcast_to(old[:, None], (1, 2, 32))
        labels = np.zeros((16, 16, 2), bool)
        labels[..., 0] = True
        scores = np.zeros((2, 26, 3, 16, 16))
        scores[:, 0, 2] = 1
        scores[:, 3, 0] = 1
        values = contexts(scores, ticks, old, truth, labels)
        np.testing.assert_array_equal(
            values[:, 0, :, 0, 0],
            [[32, 16, 32, 0, 16, 16, 16, 16, 16], [0, 16, 32, 32, 16, 16, 16, 16, 16]],
        )
        prob[0, 0, 0, 3, 0, 0] = 0
        with self.assertRaises(AssertionError):
            replay(old, prob)

    def test_latency_axes(self):
        ns = np.ones((3, 2, 2, 4, 3, 2), np.int64)
        ns[:, 1, :, 1, 2, 0] = np.arange(1, 7).reshape(3, 2)
        median, p95 = cost(ns)
        self.assertEqual(median[2, 1, 0], 3.5)
        self.assertEqual(p95[2, 1, 0], 5.75)
        np.testing.assert_array_equal(median[..., 1], 1)

    def test_paired_intervals(self):
        x = np.random.default_rng(9616).integers(33, size=(2, 2, 9, 8, 16)) / 2
        np.testing.assert_allclose(intervals(x), contrasts(x)[1], rtol=0, atol=1e-10)

    def test_thresholds(self):
        gain = np.zeros((2, 2, 9))
        gain[:, 0, 1] = 1
        gain[:, 0, 3:8] = 8
        gain[:, 1] = -1
        ci = np.ones((2, 2, 9, 2))
        ci[0, 0, 7, 0] = 0
        better, superior = masks(gain, ci, True)
        np.testing.assert_array_equal(better, [True, True])
        np.testing.assert_array_equal(superior, [False, True])
        self.assertFalse(np.asarray(masks(gain, ci, False)).any())
