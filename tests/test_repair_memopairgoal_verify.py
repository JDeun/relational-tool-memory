"""R7727. Independent synthetic trajectory and display checks."""

import unittest

import numpy as np
import rtm_repair_memopairgoal_verify as v

_WORLD = np.array(list(np.ndindex(2, 2)))


def _observe(state, side, value):
    masked = state * (_WORLD[:, side] == value)
    return masked / masked.sum()


def _map(state, side, last):
    p = state[..., _WORLD[:, side] == 1].sum()
    return last if abs(p - 0.5) <= 1e-12 else int(p > 0.5)


def _oracle(start, truth, method):
    rates = (0.2,) if method in (1, 3, 6) else (0.06, 0.18, 0.32, 0.44)
    law = np.array(
        [[[1 - 2 * p + c, p - c, p - c, c] for c in (0, p * p, p)] for p in rates]
    )

    def step(state):
        updated = state * 15 / 16 + state.mean(axis=1, keepdims=True) / 16
        return sum(updated[..., np.arange(4) ^ k] * law[..., k, None] for k in range(4))

    state = np.tile(np.eye(4)[2 * start[0] + start[1]], (len(rates), 3, 1)) / (
        3 * len(rates)
    )
    last = start[1]
    pick = np.empty_like(truth)
    double = np.empty(len(truth) // 2, bool)
    reverse = np.zeros(len(truth), bool)
    for t in range(0, len(truth), 2):
        left = truth[t, 0]
        post = _observe(step(state), 0, left)
        pred = step(post)
        wait = post.sum((0, 1)).max() + pred.sum((0, 1)).reshape(2, 2).max(0).sum()
        now = 1.0
        for r in (0, 1):
            prob = post[..., 2 * left + r].sum()
            future = step(_observe(post, 1, r)).sum((0, 1))
            same = future[[0, 3]].sum()
            now += prob * (
                max(same, 1 - same) if method in (0, 1) else future[2 * left + r]
            )
        double[t // 2] = method in (4, 5) or (method != 6 and now > wait + 1e-12)
        if double[t // 2]:
            last = truth[t, 1]
            pick[t : t + 2] = left, last
            state = step(_observe(post, 1, last))
            if method in (0, 1, 5):
                opposite = (_WORLD[:, 0] ^ _WORLD[:, 1]) != (left ^ last)
                reverse[t + 1] = state[..., opposite].sum() > 0.5 + 1e-12
        else:
            pick[t] = left, _map(post, 1, last)
            last = truth[t + 1, 1]
            state = _observe(pred, 1, last)
            pick[t + 1] = _map(state, 0, left), last
    return pick, double, reverse


def _inputs():
    rng = np.random.default_rng(91)
    return rng.integers(2, size=(1, 5, 2), dtype=np.int8), rng.integers(
        2, size=(1, 5, 64, 2), dtype=np.int8
    )


class TestPairGoalVerify(unittest.TestCase):
    def test_conditional_oracle(self):
        start, truth = _inputs()
        z = v.decisions(start, truth)
        self.assertTrue(z["reverse"][..., 5].any())
        for i, m in np.ndindex(5, 7):
            pick, double, reverse = _oracle(start[0, i], truth[0, i], m)
            np.testing.assert_array_equal(z["pick"][0, i, :, m], pick)
            np.testing.assert_array_equal(z["double"][0, i, :, m], double)
            np.testing.assert_array_equal(z["reverse"][0, i, :, m], reverse)

    def test_conditional_marginalization_and_ties(self):
        post = np.zeros((2, 4, 3, 2))
        # Identical rate marginals, but only path 0 reveals the rate through its reply.
        post[0, 0, 0, 0] = post[0, 3, 0, 1] = 0.5
        post[1, [0, 3], 0, :] = 0.25
        changes = v._kernel((0.06, 0.18, 0.32, 0.44))[1]
        _, parity, record, invert, choice, _, _ = v._values(
            post, np.array([1, 0]), changes
        )
        self.assertGreater(parity[0], parity[1])
        self.assertAlmostEqual(record[0], record[1])
        np.testing.assert_array_equal(invert, [[False, True], [False, False]])
        np.testing.assert_array_equal(choice, [1, 0])

    def test_unobserved_state_never_used(self):
        start, truth = _inputs()
        z = v.decisions(start, truth)
        for m in (0, 2, 5, 6):
            early = z["double"][..., m]
            changed = truth.copy()
            changed[:, :, 1::2, 0] ^= 1
            changed[:, :, ::2, 1] ^= ~early
            changed[:, :, 1::2, 1] ^= early
            new = v.decisions(start, changed)
            for k in z:
                np.testing.assert_array_equal(z[k][:, :, :, m], new[k][:, :, :, m])

    def test_reversal_does_not_change_chosen_world(self):
        vote = np.zeros((2, 4, 1024, 24), np.int8)
        vote[0, 0, :, 3] = np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128)
        truth = np.array([[[[0, 0], [1, 0], [1, 1], [0, 0]]]], np.int8)
        pick = np.zeros((1, 1, 4, 1, 2), np.int8)
        reverse = np.array([[[[False], [True], [False], [False]]]])
        result = v.recount({"vote": vote}, truth, pick, reverse)
        np.testing.assert_array_equal(result["restore"].ravel(), [1, 0, 0, 1])
        np.testing.assert_array_equal(result["parity"].ravel(), [1, 1, 1, 1])
        self.assertEqual(result["response"][0, 0, 0, 3], 1.0)
        self.assertEqual(result["response"][0, 0, 1, 3], 0.5)

    def test_full_synthetic_dimensions(self):
        truth = np.zeros((49, 256, 64, 2), np.int8)
        start = np.zeros((49, 256, 2), np.int8)
        z = {
            "truth": truth,
            "start": start,
            "pick": np.zeros((49, 256, 64, 7, 2), np.int8),
            "double": np.zeros((49, 256, 32, 7), bool),
            "reverse": np.zeros((49, 256, 64, 7), bool),
        }
        for m in range(7):
            z["double"][..., m] = _oracle(start[0, 0], truth[0, 0], m)[1]
        x = {"vote": np.zeros((2, 4, 1024, 24), np.int8)}
        y = {
            "restore": np.ones((49, 64, 7)),
            "parity": np.ones((49, 64, 7)),
            "response": np.full((49, 7, 2, 24), 0.5),
        }
        v.verify(x, z, y)
        z["reverse"][0, 0, 1, 0] = True
        with self.assertRaises(AssertionError):
            v.verify(x, z, y)
