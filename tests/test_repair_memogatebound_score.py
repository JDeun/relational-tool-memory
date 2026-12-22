import unittest

import numpy as np
from rtm_repair_memogatebound_score import credits, pooled


class UpperTests(unittest.TestCase):
    def test_hidden_history_does_not_reveal_label(self):
        _, prob = pooled(np.zeros((1, 2, 2, 2), int))
        self.assertEqual(prob[:, :, :, 1:].sum(), 0)
        c = np.broadcast_to([1.0, 0.0, -1.0], (*prob.shape[:-1], 3))
        got = credits(prob, c, np.ones(c.shape[:-1], int)).sum((0, 2, 3)) / 2
        np.testing.assert_allclose(
            got[0], [0.5, 0.5, 0.5, 1, 0.5, 0.25, 0.25, 1], atol=1e-12, rtol=0
        )

    def test_action_constraint(self):
        actual = credits(
            np.array([[0.8, 0.2]]), np.array([[-1.0, -1.0, -1.0]]), np.array([0])
        )
        np.testing.assert_allclose(
            actual[0], [0.2, 0.2, 0.2, 0.2, 0.8, 0, 0, 0], atol=1e-12
        )

    def test_reject_negative_action(self):
        with self.assertRaises(ValueError):
            credits(
                np.array([[0.5, 0.5]]), np.array([[1.0, 0.0, -1.0]]), np.array([-1])
            )
