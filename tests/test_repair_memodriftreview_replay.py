"""Check R8113 table replay against repeated forward filtering."""

import unittest

import numpy as np
from rtm_repair_memodriftreview_replay import replay


def _forward(h, test_time=None, bit=None):
    mass = np.repeat(np.eye(4)[h["initial"], None, :] / 4, 4, axis=1)
    for t in range(4):
        cause = mass * (7 / 8) + mass.sum(axis=1, keepdims=True) / 32
        next_mass = cause.sum(axis=2, keepdims=True) / 16
        mass = next_mass + 0.75 * np.stack(
            [cause[:, c, np.arange(4) ^ c] for c in range(4)], axis=1
        )
        true = (np.arange(4) >> (1 - t % 2)) & 1
        e = h["error"][:, t, None]
        mass *= np.where(h["obs"][:, t, None] == true, 1 - e, e)[:, None, :]
        if test_time == t:
            mass *= true == bit
    return mass.sum(axis=1)


def _fixture():
    # All combinations of initial state, observed replies and high-error location.
    row = np.arange(1024)
    h = {
        "initial": row % 4,
        "obs": (row[:, None] >> np.arange(2, 6)) & 1,
        "error": (1 + 6 * np.eye(4)[(row // 64) % 4]) / 16,
    }
    base = _forward(h)
    h["belief"] = base / base.sum(-1, keepdims=True)
    joint = np.empty((1024, 4, 2, 4))
    for t in range(4):
        for bit in (0, 1):
            joint[:, t, bit] = _forward(h, t, bit) / base.sum(-1, keepdims=True)
    h["joint"] = joint
    v = h["value"] = joint.max(-1).sum(-1)
    best = np.where(v >= v.max(-1, keepdims=True) - 1e-12, np.arange(4), -1).max(-1)
    random = np.random.default_rng(811302).integers(4, size=1024)
    pick = h["pick"] = np.column_stack(
        (best, np.full(1024, 3), (row // 64) % 4, random)
    )
    exact = h["obs"][row[:, None], pick] ^ ((row // 256) % 2)[:, None]
    states = np.empty((1024, 5), dtype=int)
    for i in range(5):
        x = h["belief"] if i == 0 else joint[row, pick[:, i - 1], exact[:, i - 1]]
        states[:, i] = np.round(x / x.sum(-1, keepdims=True), 11).argmax(-1)
    return h, exact, states


class ReviewReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h, cls.exact, cls.states = _fixture()

    def test_public_histories_and_corrected_states(self):
        result = replay(self.h, self.exact, self.states)
        np.testing.assert_array_equal(result, self.states)
        self.assertFalse(np.shares_memory(result, self.states))
        self.assertTrue((result[:, 1:] != result[:, :1]).any())
        np.testing.assert_array_equal(result[:, 2] & 1, self.exact[:, 1])

    def test_tampering(self):
        for key in ("value", "belief", "joint", "pick"):
            altered = self.h[key].copy()
            if key == "pick":
                altered[0, 3] ^= 1
            else:
                altered.flat[0] += 0.0001
            with self.subTest(key=key), self.assertRaisesRegex(AssertionError, key):
                replay({**self.h, key: altered}, self.exact, self.states)
        with self.assertRaisesRegex(AssertionError, "states"):
            replay(self.h, self.exact, self.states ^ 1)

    def test_duplicate_review_and_error_contract(self):
        exact = self.exact.copy()
        row = np.flatnonzero(self.h["pick"][:, 2] == 3)[0]
        exact[row, 2] ^= 1
        with self.assertRaisesRegex(ValueError, "conflicting"):
            replay(self.h, exact, self.states)
        with self.assertRaisesRegex(ValueError, "error"):
            replay(
                {**self.h, "error": np.full((1024, 4), 1 / 16)}, self.exact, self.states
            )
        with self.assertRaisesRegex(ValueError, "exact"):
            replay(self.h, self.exact.astype(float), self.states)
