"""R7764. Independent floating-state replay and family-level synthetic checks."""

import unittest

import numpy as np
import rtm_repair_memoretrust_verify as v


def _oracle(y):
    r = y["riskgroups"]
    states = np.empty((4, 4, 2, 2, 64, 3))
    groups = np.zeros((4, 4, 2, 4, 2, 16, 3, 5))
    for i, d, b in np.ndindex(4, 4, 2):
        interval = (64, 32, 16, 8)[d]
        low, high = ((0.20, 0.30), (0.15, 0.35), (0.10, 0.40), (0.05, 0.45))[i]
        for m, limit in enumerate((6, 192)):
            scores = np.arange(-limit, limit + 1)
            mass = (scores == 0).astype(float)
            p_high = np.where(scores > 2, 1.0, np.where(scores < -2, 0.0, 0.5))
            destinations = [
                np.clip(scores + j, -limit, limit) + limit for j in (3, -1, -3, 1)
            ]
            for t in range(64):
                wrong = (t // interval + b) % 2
                a, l = (low, high) if wrong else (high, low)
                pos = mass[scores > 2].sum()
                neg = mass[scores < -2].sum()
                mid = mass[abs(scores) <= 2].sum()
                states[i, d, b, m, t] = pos, mid, neg
                value = groups[i, d, b, t // 16]
                margin = r[wrong, i + 1, ..., 1]
                follow = r[wrong, i + 1, ..., 2]
                opposite = r[1 - wrong, i + 1, ..., 2]
                value[..., m] += (pos * follow + mid * margin + neg * opposite) / 16
                if m == 0:
                    value[..., 2] += margin / 16
                    value[..., 3] += follow / 16
                    value[..., 4] += (opposite if wrong else follow) / 16
                h = mass * p_high
                other = mass * (1 - p_high)
                weights = (h * a, h * (1 - a), other * l, other * (1 - l))
                mass = sum(
                    np.bincount(ids, w, minlength=len(scores))
                    for ids, w in zip(destinations, weights, strict=True)
                )
    return states, groups


class TestRetrustVerify(unittest.TestCase):
    def test_independent_dense_reference(self):
        rng = np.random.default_rng(7764)
        y = {"riskgroups": rng.random((2, 5, 2, 16, 3, 5))}
        state, groups = _oracle(y)
        result = v.verify(y, {"state": state}, {"groups": groups})
        np.testing.assert_allclose(result["state"].sum(-1), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(result["groups"], groups, atol=1e-13, rtol=0)

    def test_precheck_and_schedule(self):
        state = v._states()
        np.testing.assert_array_equal(state[..., 0, 1], 1)
        np.testing.assert_array_equal(state[3, 0, 0, 0, 1], [0.225, 0.75, 0.025])
        np.testing.assert_array_equal(state[3, 0, 1, 1, 1], [0.025, 0.75, 0.225])
        for schedule, when in enumerate((32, 16, 8), start=1):
            np.testing.assert_array_equal(
                state[:, 0, :, :, : when + 1], state[:, schedule, :, :, : when + 1]
            )
            self.assertTrue(
                np.any(
                    state[:, 0, :, :, when + 1] != state[:, schedule, :, :, when + 1]
                )
            )
        # Two updates can reach the cap but never exceed it.
        np.testing.assert_array_equal(state[:, :, :, 0, :3], state[:, :, :, 1, :3])
        self.assertTrue(np.any(state[:, :, :, 0, 10] != state[:, :, :, 1, 10]))

    def test_constant_arms_and_eight_step_reversal(self):
        r = np.zeros((2, 5, 2, 16, 3, 5))
        r[:, 1:, ..., 1] = 0.375
        r[0, 1:, ..., 2] = 1.0
        state = v._states()
        groups = v._groups(r, state)
        np.testing.assert_array_equal(groups[..., 2], 0.375)
        np.testing.assert_array_equal(groups[..., 4], 1.0)
        np.testing.assert_array_equal(groups[:, 3, ..., 3], 0.5)
        np.testing.assert_array_equal(groups[:, 1, 0, :2, ..., 3], 1.0)
        np.testing.assert_array_equal(groups[:, 1, 0, 2:, ..., 3], 0.0)
        np.testing.assert_array_equal(groups[:, 2, 1, ::2, ..., 3], 0.0)
        np.testing.assert_array_equal(groups[:, 2, 1, 1::2, ..., 3], 1.0)
        np.testing.assert_allclose(
            groups[:, :, 0, ..., :2], groups[:, :, 1, ..., :2], atol=1e-15, rtol=0
        )

    def test_invalid_traces_and_groups(self):
        y = {"riskgroups": np.full((2, 5, 2, 16, 3, 5), 0.5)}
        state = v._states()
        groups = np.full((4, 4, 2, 4, 2, 16, 3, 5), 0.5)
        state[3, 1, 1, 0, 40, 1] += 1e-5
        with self.assertRaises(AssertionError):
            v.verify(y, {"state": state}, {"groups": groups})
        state = v._states()
        groups[0, 1, 1, 2, 0, 12, 2, 3] += 0.1
        with self.assertRaises(AssertionError):
            v.verify(y, {"state": state}, {"groups": groups})
        y["riskgroups"][0, 2, 1, 9, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            v._groups(y["riskgroups"], state)
