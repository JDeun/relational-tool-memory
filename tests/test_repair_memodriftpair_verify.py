"""Synthetic checks of independent changes, assignment ties and paired intervals."""

import unittest

import numpy as np
import rtm_repair_memodriftpair_verify as replay


def fixture():
    keys = np.zeros((768, 8), int)
    match = np.empty(512, int)
    target = np.empty((32, 4, 2), int)
    allowed = np.ones((32, 4, 2, 2, 8), bool)
    amount = np.full((2, 32, 4, 2, 19), 6, dtype=np.int64)
    amount[..., 1, 8] = 7
    neural = np.zeros((2, 32, 4, 2, 8))
    for g, state, order, q in np.ndindex(32, 4, 2, 2):
        row = 16 * g + 4 * state + 2 * order + q
        past, lane = g // 2 % 2, g // 4 % 2
        a, b = divmod(state, 2)
        cards = [(1, 1 - a), (0, b)]
        keys[256 + row] = [past, 1, 1, lane, *cards[order], *cards[1 - order]]
        source = q ^ (g % 2)
        match[row] = source ^ order
        answer = 6 + (past ^ (a, b)[source])
        target[g, state, q] = answer
        allowed[g, state, q, lane, answer:] = False
        neural[:, g, state, q, 0] = answer - 6.5
        amount[:, g, state, q, 0] = answer
        amount[:, g, state, q, 9:] = 6 + (past ^ (a, b)[q])
    d = {"keys": keys, "match": match, "target": target, "allowed": allowed}
    y = {
        "amount": amount,
        "neural": neural,
        "binding": np.zeros((2, 32, 4, 10)),
        "restored": np.array([True, False]),
    }
    # Every zero binding chooses card zero for the first query. Only even
    # providers match that assignment. Always six and forced opposites cannot
    # succeed on all eight requests at any provider.
    wins = np.zeros((2, 32, 19), bool)
    wins[..., 0] = True
    wins[:, ::2, 9:] = True
    accuracy = np.full((2, 2, 19), 0.5)
    accuracy[..., 0] = 1
    accuracy[:, 0, 9:] = 1
    indices = np.random.default_rng(810402).integers(32, size=(4096, 32))
    interval = np.ones((2, 3, 2))
    interval[:, 2] = np.quantile((indices % 2).mean(1), [0.025, 0.975])
    z = {
        "wins": wins,
        "counts": wins.sum(1),
        "accuracy": accuracy,
        "delta": np.array([[1, 1, 0.5]] * 2),
        "interval": interval,
        "improved": np.array([True, False]),
        "internal": np.array([True, False]),
    }
    return d, y, z


class DriftReplay(unittest.TestCase):
    def test_exact_zero_and_display_reversal(self):
        d, y, z = fixture()
        result = replay.verify(d, y, z)
        for key in z:
            np.testing.assert_array_equal(result[key], z[key])
        y["binding"][0, :, :, 0] = -1
        y["neural"][0, :, :, 0, 4] = 0.4
        amount = replay._actions(y, replay._public(d["keys"]))
        np.testing.assert_array_equal(amount[0, ..., 9], y["amount"][0, :, :, ::-1, 9])
        np.testing.assert_array_equal(amount[0, ..., 8], np.tile([7, 6], (32, 4, 1)))

    def test_each_control_family_reselected(self):
        d, y, _ = fixture()
        actions = y["amount"]
        for left, right in ((1, 5), (2, 6), (9, 18)):
            actions[:, :16, :, :, left] = d["target"][:16]
            actions[:, 16:, :, :, left] = 6
            actions[:, :16, :, :, right] = 6
            actions[:, 16:, :, :, right] = d["target"][16:]
        actions[..., 10:18] = 6
        z = replay._grade(actions, d["target"], y["restored"])
        indices = np.random.default_rng(810402).integers(32, size=(4096, 32))
        left = (indices < 16).sum(1)
        quantiles = np.quantile(np.minimum(left, 32 - left) / 32, [0.025, 0.975])
        np.testing.assert_array_equal(z["interval"], np.tile(quantiles, (2, 3, 1)))

    def test_independent_gates(self):
        d, y, _ = fixture()
        actions = y["amount"]
        restored = np.ones(2, bool)
        # Eight providers each miss a single request. Complete count is 24.
        actions[:, :8, 0, 0, 0] = 13 - actions[:, :8, 0, 0, 0]
        actions[:, :20, :, :, 4] = d["target"][:20]
        actions[0, :24, :, :, 3] = d["target"][:24]
        actions[1, :24, :, :, 7] = d["target"][:24]
        z = replay._grade(actions, d["target"], restored)
        np.testing.assert_array_equal(z["improved"], True)
        np.testing.assert_array_equal(z["internal"], False)
        # Keep the same count but fail conditional accuracy or the four-pair margin.
        actions[0, :8, 3, :, 0] = 13 - actions[0, :8, 3, :, 0]
        actions[1, 20, :, :, 4] = d["target"][20]
        z = replay._grade(actions, d["target"], restored)
        np.testing.assert_array_equal(z["counts"][:, 0], 24)
        np.testing.assert_array_equal(z["improved"], False)

    def test_reject_corruption(self):
        d, y, z = fixture()
        for source, key, idx in (
            (d, "keys", (256, 7)),
            (d, "match", 2),
            (d, "target", (0, 1, 1)),
            (d, "allowed", (0, 0, 0, 0, 0)),
            (y, "amount", (1, 0, 2, 0, 0)),
            (z, "counts", (0, 8)),
            (z, "interval", (1, 2, 1)),
        ):
            original = source[key][idx]
            source[key][idx] = 1 - original
            with self.subTest(field=key), self.assertRaises(AssertionError):
                replay.verify(d, y, z)
            source[key][idx] = original
        y["binding"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            replay.verify(d, y, z)
