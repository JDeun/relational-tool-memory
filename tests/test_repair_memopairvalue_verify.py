"""R7712. Synthetic full-state oracle and withheld-answer tests."""

import unittest

import numpy as np
import rtm_repair_memopairvalue_verify as v
from test_repair_memocaution_verify import _reference

_WORLD = np.array(list(np.ndindex(2, 2)))


def _step(state):
    change = np.array(
        [[0.60, 0.20, 0.20, 0], [0.64, 0.16, 0.16, 0.04], [0.80, 0, 0, 0.20]]
    )
    refreshed = state * 15 / 16 + state.mean(axis=0) / 16
    return sum(refreshed[:, np.arange(4) ^ k] * change[:, k, None] for k in range(4))


def _observe(state, side, val):
    out = state * (_WORLD[:, side] == val)
    return out / out.sum()


def _map(state, side, last):
    p = state[:, _WORLD[:, side] == 1].sum()
    return last if abs(p - 0.5) <= 1e-12 else int(p > 0.5)


def _oracle(start, truth):
    state = np.tile(np.eye(4)[2 * start[0] + start[1]], (3, 1)) / 3
    last = start[1]
    pick = np.empty_like(truth)
    double = np.empty(len(truth) // 2, bool)
    for t in range(0, len(truth), 2):
        l = truth[t, 0]
        post = _observe(_step(state), 0, l)
        pred = _step(post)
        split = post.sum(0).max() + pred.sum(0).reshape(2, 2).max(0).sum()
        # Score each possible immediate revelation by a full posterior
        # transition rather than conditioning on the actual reply.
        now = 1.0
        for r in (0, 1):
            mass = post[:, 2 * l + r].sum()
            now += mass * _step(_observe(post, 1, r))[:, 2 * l + r].sum()
        double[t // 2] = now > split + 1e-12
        if double[t // 2]:
            last = truth[t, 1]
            pick[t : t + 2] = l, last
            state = _step(_observe(post, 1, last))
        else:
            pick[t] = l, _map(post, 1, last)
            last = truth[t + 1, 1]
            state = _observe(pred, 1, last)
            pick[t + 1] = _map(state, 0, l), last
    return pick, double


def _inputs():
    rng = np.random.default_rng(7712)
    return (
        rng.integers(2, size=(1, 6, 2), dtype=np.int8),
        rng.integers(2, size=(1, 6, 64, 2), dtype=np.int8),
    )


class TestPairValueVerify(unittest.TestCase):
    def test_full_state_oracle_and_fixed_controls(self):
        start, truth = _inputs()
        z = v.decisions(start, truth)
        seen = np.where(np.arange(64) % 2, truth[..., 1], truth[..., 0])
        fixed = _reference(start, seen)
        np.testing.assert_array_equal(
            z["pick"][:, :, :, [1, 2, 4]], fixed[:, :, :, [1, 2, 3]]
        )
        np.testing.assert_array_equal(
            z["pick"][:, :, :, 3], np.repeat(truth[:, :, ::2], 2, axis=2)
        )
        np.testing.assert_array_equal(z["double"][..., 3], True)
        np.testing.assert_array_equal(z["double"][..., [1, 2, 4]], False)
        for j in range(6):
            pick, double = _oracle(start[0, j], truth[0, j])
            np.testing.assert_array_equal(z["pick"][0, j, :, 0], pick)
            np.testing.assert_array_equal(z["double"][0, j, :, 0], double)

    def test_unpurchased_observations_do_not_enter_state(self):
        start, truth = _inputs()
        z = v.decisions(start, truth)
        early = z["double"][..., 0]
        self.assertTrue(early.any() and not early.all())
        changed = truth.copy()
        changed[:, :, 1::2, 0] ^= 1
        changed[:, :, ::2, 1] ^= ~early
        changed[:, :, 1::2, 1] ^= early
        new = v.decisions(start, changed)
        np.testing.assert_array_equal(z["double"][..., 0], new["double"][..., 0])
        np.testing.assert_array_equal(z["pick"][:, :, :, 0], new["pick"][:, :, :, 0])

    def test_initial_tie_policy_and_value_formula(self):
        post = np.array(
            [[[0.5, 0.5], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.5, 0.5], [0.0, 0.0]]]
        )
        both, split, choice, _, _ = v._values(post, np.array([1, 0]))
        np.testing.assert_array_equal(choice, [1, 0])
        np.testing.assert_allclose(split, [1.3, 1.3])
        np.testing.assert_allclose(both, 1.6 + (15 * np.array([0.0, 0.04]) + 0.08) / 16)

    def test_complete_recount_with_fixed_world(self):
        truth = np.zeros((49, 256, 64, 2), np.int8)
        start = np.zeros((49, 256, 2), np.int8)
        z = {
            "start": start,
            "truth": truth,
            "pick": np.zeros((49, 256, 64, 5, 2), np.int8),
            "double": np.zeros((49, 256, 32, 5), bool),
        }
        z["double"][..., 3] = True
        z["double"][..., 0] = _oracle(start[0, 0], truth[0, 0])[1]
        x = {"vote": np.zeros((2, 4, 1024, 20), np.int8)}
        x["vote"][0, 0, :, 3] = np.tile([1, -1, -1, 1, -1, 1, 1, -1], 128)
        y = {"restore": np.ones((49, 64, 5)), "response": np.full((49, 5, 2, 20), 0.5)}
        y["response"][:, :, 0, 3] = 1.0
        v.verify(x, z, y)
        z["double"][0, 0, 0, 0] ^= True
        with self.assertRaises(AssertionError):
            v.verify(x, z, y)
