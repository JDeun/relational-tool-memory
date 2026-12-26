import unittest

import numpy as np
import rtm_trace_suspend_detail as detail


class AttributionTests(unittest.TestCase):
    def test_opposite_directions(self):
        choice = np.array([[True, False, True], [False, True, True]])[
            None, :, None, None, :
        ]
        loss = np.array([[0.65, 2, 0.65], [1, 3.65, 0.65]])[None, :, None, None, :]
        count, impact = detail.attribute(choice, loss)
        np.testing.assert_array_equal(count[0, 1, 0], [1, 1])
        np.testing.assert_allclose(impact[0, 1, 0, 0] * 384, [0.35, 1.65])
        np.testing.assert_array_equal(count[0, 0, 0], [0, 0])
        np.testing.assert_allclose(impact.sum(-1), (loss - loss[:, :1]).sum(-1) / 384)

    def test_unrelated_cost(self):
        choice = np.zeros((1, 2, 1, 1, 1), bool)
        with self.assertRaisesRegex(ValueError, "different costs"):
            detail.attribute(choice, np.arange(2).reshape(choice.shape))

    def test_no_winner_assumption(self):
        choice = np.array([True, False]).reshape(1, 2, 1, 1, 1)
        loss = choice * 0.65
        count, impact = detail.attribute(choice, loss)
        self.assertLess(impact[0, 1, 0, 0, 0], 0)
        self.assertEqual(count.sum(), 1)
