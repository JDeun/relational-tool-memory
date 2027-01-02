"""Counterfactual response parity and action-specific gating."""

import unittest

import numpy as np
import rtm_repair_odd_response as response
import rtm_repair_odd_score as score

policy = score.policy


class TestOdd(unittest.TestCase):
    def test_reversing_both_sources_is_an_involution(self):
        x = np.array([[1.0, -2.0, 0.0, 4.0, 0.0, 5.0, 8.0, -1.0]])
        odd, even = policy.split(x)
        np.testing.assert_array_equal(odd + even, x)
        np.testing.assert_array_equal(odd.reshape(-1, 4)[:, ::-1], -odd.reshape(-1, 4))
        np.testing.assert_array_equal(even.reshape(-1, 4)[:, ::-1], even.reshape(-1, 4))
        with self.assertRaises(ValueError):
            policy.split(x[:, :7])

    def test_selective_uses_same_action_only(self):
        xy = np.array([[0.2, -0.4], [0.2, 0.4], [-0.2, -0.4], [-0.2, 0.4]])
        post = np.array([[[[1.0, 2.0, 3.0, 4.0]]]])
        packet = {
            "margin": post,
            "base": np.array([0.0]),
            "external": post,
            "pure": np.ones((1, 1, 2)),
        }
        signs, _, _ = policy.reads(packet, xy)
        np.testing.assert_array_equal(signs[0, 0, 0], [-1, 1, 1, 1])
        np.testing.assert_array_equal(signs[0, 1, 0], [1, -1, 1, 1])
        np.testing.assert_array_equal(signs[0, 4, 0], [1, 1, 1, -1])

    def test_group_and_ticket_dimensions_are_separate(self):
        a = np.tile([True, False, False, True], 1024)
        x = np.zeros((2, 3, 4096))
        x[1, 1, 2048:] = 1
        x[0, 0, a] = 0.5
        out = response.average(x, a)
        self.assertEqual(out.shape, (2, 3, 2, 2))
        np.testing.assert_array_equal(out[1, 1], [[0, 0], [1, 1]])
        np.testing.assert_array_equal(out[0, 0], [[0.5, 0], [0.5, 0]])

    def test_ties_break_independently(self):
        x = np.array([1.0, 0.0, -1.0, 1.0])
        np.testing.assert_array_equal(response.invariant(x), [1, 0.5, 0.5, 1])

    def test_one_failed_recovery_stops_acceptance(self):
        agree = np.full((2, 2, 40, 2), 0.7)
        agree[:, :, 3] = 0.704
        agree[:, :, 30] = 0.702
        clash = np.full_like(agree, 0.6)
        self.assertTrue(score.gates((agree + clash) / 2, agree, clash)["adopt"][0])
        agree[1, 0, 3, 0] = 0.705
        self.assertFalse(score.gates((agree + clash) / 2, agree, clash)["adopt"][0])
