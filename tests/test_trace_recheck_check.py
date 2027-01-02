"""Synthetic independent checks of reactivation decision criteria."""

import unittest

import numpy as np
from rtm_trace_recheck_check import verify


class TestTraceRecheck(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros((4, 256, 24, 8), dtype=np.uint8)
        self.choice = np.zeros((2, 14, 4, 256, 8), dtype=bool)
        self.choice[:, 0, [1, 3], :, 1:] = True

    def price(self):
        return np.where(self.choice, 0.65, 8).mean(axis=-1)

    def gates(self):
        return verify(self.state, self.choice, self.price())

    def test_each_comparison(self):
        result = self.gates()
        self.assertEqual(
            set(result), {"improved", "mixing", "robust", "unique", "distinguish"}
        )
        for flag in result.values():
            self.assertEqual(flag.dtype, np.bool_)
            np.testing.assert_array_equal(flag, [True, True])
        self.choice[0, 1, 3] = self.choice[0, 0, 3]
        self.choice[1, 2, 1] = self.choice[1, 0, 1]
        result = self.gates()
        np.testing.assert_array_equal(result["improved"], [False, True])
        np.testing.assert_array_equal(result["robust"], [True, False])
        np.testing.assert_array_equal(result["unique"], [True, False])
        self.assertTrue(result["distinguish"].all())

    def test_response_required_and_direct_controls(self):
        self.choice[0, 0, 0] = self.choice[0, 0, 1]
        self.choice[1, 4:7] = self.choice[1, 0]
        for key in ("distinguish", "robust", "unique"):
            np.testing.assert_array_equal(self.gates()[key], [False, True])
        for arm in range(7, 14):
            with self.subTest(arm=arm):
                self.choice[1, arm] = self.choice[1, 0]
                self.assertFalse(self.gates()["unique"][1])
                self.choice[1, arm] = False

    def test_world_specific_harm(self):
        self.choice[0, [1, 3, 7], 2, :, 1] = True
        self.choice[1, 2, 0, :, 1] = True
        result = self.gates()
        np.testing.assert_array_equal(result["improved"], [False, True])
        np.testing.assert_array_equal(result["robust"], [True, False])
        self.assertFalse(result["unique"].any())
        self.assertTrue(result["mixing"].all())

    def test_four_worlds_are_one_paired_history(self):
        self.choice[0] = False
        self.choice[0, 0, :, :140, 1] = True
        self.choice[0, 3, :, 140:, 1] = True
        # Counting the four identical copies independently would pass the gate.
        delta = self.price()[0, 3] - self.price()[0, 0]
        self.assertGreater(delta.mean(), 0.01)
        self.assertGreater(delta.mean(), 2 * delta.std(ddof=1) / np.sqrt(delta.size))
        np.testing.assert_array_equal(self.gates()["mixing"], [False, True])

    def test_replay_and_initial_choice(self):
        self.state[:, :, :16] = 1
        self.state[0, 0, 17] = [0, 3, 2, 1, 1, 1, 2, 1]
        self.choice[1, 13, 0, 0, 1] = True
        cost = self.price()
        cost[:, :, 0, 0] -= 6 / 8
        cost[1, 13, 0, 0] = (7 * 8 + 4.65) / 8
        verify(self.state, self.choice, cost)
        cost[1, 13, 0, 0] += 1e-10
        with self.assertRaisesRegex(ValueError, "replay"):
            verify(self.state, self.choice, cost)
        self.choice[1, 13, 2, 3, 0] = True
        with self.assertRaisesRegex(ValueError, "group 17"):
            verify(self.state, self.choice, cost)
