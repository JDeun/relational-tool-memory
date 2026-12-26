import unittest

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_replay as s


class TestOrderReplay(unittest.TestCase):
    def test_score(self):
        raw = np.array([[2.0, 1.0, -3.0, 8.0]])
        pair = np.array([[[0, 0, 1], [1, 1, 0]], [[0, 1, 1], [1, 1, 1]]])
        x = s.logits(raw, np.array([0.5]), pair)
        np.testing.assert_allclose(x, [[-0.5, 17.5]])
        np.testing.assert_array_equal(
            x, s.logits(raw, np.array([0.5]), pair[:, :, ::-1])
        )
        with self.assertRaises(ValueError):
            s.logits(raw, np.array([0.5]), pair + 1)

    def test_more_relations(self):
        r = np.array([[[1.0, 2.0, 3.0, 4.0]]])
        x = np.ones((3, 2, 6))
        np.testing.assert_array_equal(s.logits(r, np.array([[2.0]]), x), 26.0)

    def test_arms(self):
        self.assertEqual(len(s.METHOD), len(s.live.ARMS))
        np.testing.assert_array_equal(s.METHOD[5:], 0)
