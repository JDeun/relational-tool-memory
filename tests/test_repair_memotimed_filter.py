"""Synthetic fixed-budget timing and counterfactual replay checks."""

import unittest

import numpy as np
from rtm_repair_memotimed_filter import _select, infer
from test_repair_memodriftprobe_filter import transition


def reference(initial, obs, flag, reviews, end=24):
    """Replay fixed decisions with an explicit 32-state transition matrix."""
    matrix = np.kron(np.array([[15, 1], [1, 15]]) / 16, transition())
    regime, state, _ = np.indices((2, 4, 4)).reshape(3, -1)
    mass = (initial[:, None] == state) / 8
    pre = np.empty((len(initial), end), int)
    paths = np.empty_like(pre)
    gain = np.empty((len(initial), end))
    for t in range(end):
        bit = (state >> (1 - t % 2)) & 1
        error = (1 + 6 * (regime ^ flag[:, t, None])) / 16
        mass = (mass @ matrix) * np.where(bit == obs[:, t, None], 1 - error, error)
        mass /= mass.sum(1, keepdims=True)
        before = mass.reshape(-1, 2, 4, 4).sum((1, 3))
        pre[:, t] = (before >= before.max(1, keepdims=True) - 1e-12).argmax(1)
        expected = np.zeros(len(mass))
        for outcome in (0, 1):
            candidate = mass * (bit == outcome)
            prob = candidate.sum(1)
            conditional = candidate.reshape(-1, 2, 4, 4).sum((1, 3)) / prob[:, None]
            expected += prob * conditional.max(1)
        gain[:, t] = expected - before.max(1)
        selected = reviews[:, t, None]
        mass *= (selected < 0) | (bit == selected)
        mass /= mass.sum(1, keepdims=True)
        after = mass.reshape(-1, 2, 4, 4).sum((1, 3))
        paths[:, t] = (after >= after.max(1, keepdims=True) - 1e-12).argmax(1)
    return pre, paths, gain


class TestTimedFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(87123)
        cls.initial = rng.integers(4, size=(2, 128))
        cls.obs, cls.flag, cls.truth = rng.integers(2, size=(3, 2, 128, 24))
        cls.calls = []

        def reveal(t, mask):
            if mask.shape != (2, 128, 6) or mask.dtype != bool or t != len(cls.calls):
                raise AssertionError("One selection per policy and tick is required")
            cls.calls.append(mask.copy())
            return np.where(mask, cls.truth[:, :, t, None], -1)

        cls.x = infer(cls.initial, cls.obs, cls.flag, reveal)

    def test_budget_and_threshold_schedule(self):
        seen = np.stack(self.calls, axis=2)
        self.assertEqual(len(self.calls), 24)
        np.testing.assert_array_equal(
            self.x["review"], np.where(seen, self.truth[..., None], -1)
        )
        np.testing.assert_array_equal(seen[..., 5], False)
        for block in range(4):
            times = 6 * block + block % 2 + 2 * np.arange(3)
            chunk = seen[:, :, 6 * block : 6 * block + 6, :5]
            np.testing.assert_array_equal(chunk.sum(axis=2), 1)
            selections = chunk.argmax(axis=2) + 6 * block
            np.testing.assert_array_equal(
                selections[..., 1:4], np.broadcast_to(times, (2, 128, 3))
            )
            gain = self.x["gain"][:, :, times]
            adaptive = np.where(
                gain[:, :, 0] >= 0.20 - 1e-12,
                times[0],
                np.where(gain[:, :, 1] >= 0.15 - 1e-12, times[1], times[2]),
            )
            bad = np.where(
                self.flag[:, :, times[0]],
                times[0],
                np.where(self.flag[:, :, times[1]], times[1], times[2]),
            )
            np.testing.assert_array_equal(selections[..., 0], adaptive)
            np.testing.assert_array_equal(selections[..., 4], bad)
        for t, threshold in ((0, 0.20), (2, 0.15)):
            chosen = _select(
                t,
                threshold - np.array([0, 5e-13, 2e-12]),
                np.zeros(3),
                np.zeros((3, 6), bool),
            )
            np.testing.assert_array_equal(chosen[:, 0], [True, True, False])

    def test_replay_and_shadow(self):
        initial = self.initial.ravel()
        obs, flag = (a.reshape(-1, 24) for a in (self.obs, self.flag))
        for arm in range(6):
            masked = self.x["review"][..., arm].reshape(-1, 24)
            pre, paths, gain = reference(initial, obs, flag, masked)
            np.testing.assert_array_equal(self.x["pre"][..., arm].reshape(-1, 24), pre)
            np.testing.assert_array_equal(
                self.x["paths"][..., arm].reshape(-1, 24), paths
            )
            if arm == 0:
                np.testing.assert_allclose(
                    self.x["gain"].reshape(-1, 24), gain, atol=1e-14, rtol=0
                )
        adaptive = self.x["review"][..., 0].reshape(-1, 24)
        shadow = np.full_like(adaptive, -1)
        for t in range(22):
            used = adaptive[:, t] >= 0
            if used.any():
                masked = adaptive[used].copy()
                masked[:, t] = -1
                _, counter, _ = reference(
                    initial[used], obs[used], flag[used], masked, t + 3
                )
                shadow[used, t] = counter[:, -1]
        np.testing.assert_array_equal(self.x["shadow"].reshape(-1, 24), shadow)

    def test_current_reply_does_not_select_itself(self):
        def reveal(t, mask):
            return np.where(mask, self.truth[:, :, t, None] ^ (t >= 11), -1)

        changed = infer(self.initial, self.obs, self.flag, reveal)
        for k in ("pre", "gain"):
            np.testing.assert_array_equal(self.x[k][:, :, :12], changed[k][:, :, :12])
        np.testing.assert_array_equal(
            self.x["review"][:, :, 11] >= 0, changed["review"][:, :, 11] >= 0
        )
        self.assertTrue(
            (changed["paths"][:, :, 11, 3] != self.x["paths"][:, :, 11, 3]).all()
        )
        np.testing.assert_array_equal(changed["paths"][..., 5], self.x["paths"][..., 5])

    def test_reject_unrequested_or_missing_bits(self):
        for answer in (0, -1, 2):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                infer(
                    self.initial,
                    self.obs,
                    self.flag,
                    lambda t, m, a=answer: np.full(m.shape, a),
                )
