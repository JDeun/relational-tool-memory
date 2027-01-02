"""Causal and budget checks on synthetic histories, without any saved traces."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_nextcheck_online as online

SETTING = (0.5, 1.5, 96)
A = np.array([0, 0.8, 0.06, 0.27, 0.47])
B = np.array([0.55, 0, 0.12, 0.62, 0.47])


def reference(coins, hidden, rule):
    """Simulate one reader. Enumerate both possible replies for each purchase."""
    grid = np.arange(1, 40, 2) / 40
    prior = np.sqrt((1 - grid) / grid)
    prior /= prior.sum()
    post = np.stack([prior, prior])

    def reset(state):
        return (95 * state + prior) / 96

    def value(state):
        p, q = state @ grid
        # Average over all four sign combinations of the two contributions.
        u, v = (1 - 2 * p) * A, (1 - 2 * q) * B
        recovery = 0.21375 * (abs(u + v) + abs(u - v)).mean() / 2
        return np.array([-(p * (1 - p) + q * (1 - q)) / 2, recovery])

    selected, answers, predictions = [], [], []
    previous = []
    for t, coin in enumerate(coins):
        state = reset(post)
        mean = state @ grid
        predictions.append(mean)
        post = state.copy()
        if coin < 0:
            selected.append(-1)
            answers.append(-1)
            continue
        gain = np.zeros((2, 2))
        if t + 1 < len(coins):
            for i in range(2):
                for likelihood in (grid, 1 - grid):
                    branch = state.copy()
                    branch[i] *= likelihood
                    prob = branch[i].sum()
                    branch[i] /= prob
                    gain[:, i] += prob * value(reset(branch))
                gain[:, i] -= value(reset(state))
        scores = [
            mean * (1 - mean),
            ((grid - mean[:, None]) ** 2 * state).sum(1),
            gain[0],
            gain[1],
            gain[0],
            gain[1],
        ]
        source = int(coin) if not previous else 1 - previous[-1]
        if rule == 0:
            source = int(coin)
        if rule >= 2:
            x, y = scores[rule - 2]
            forced = rule >= 6 and len(previous) >= 3 and len(set(previous[-3:])) == 1
            if abs(x - y) > 1e-14 and not forced:
                source = int(y > x)
        selected.append(source)
        previous.append(source)
        bit = hidden[t, source]
        answers.append(int(bit))
        post[source] *= grid if bit else 1 - grid
        post[source] /= post[source].sum()
    return np.array(selected), np.array(answers), np.array(predictions)


def simulate(coins, hidden):
    available = np.broadcast_to(
        coins.reshape(-1, coins.shape[-1]) >= 0, hidden.shape[:-1]
    )
    return online.acquire(
        coins, online.observer(hidden, available), online.Bank(A, B), SETTING
    )


class NextcheckOnlineTest(unittest.TestCase):
    def test_scalar_policies_including_ties_and_signs(self):
        self.assertEqual(
            online.source.RULES,
            (
                "random",
                "alternate",
                "entropy",
                "latentVariance",
                "brier",
                "action",
                "brierLimit",
                "actionLimit",
            ),
        )
        rng = np.random.default_rng(19)
        flips = rng.integers(2, size=(2, 2, 16), dtype=np.int8)
        opportunity = rng.integers(2, size=(2, 2, 16, 1)) == np.arange(2)
        coins = np.where(opportunity, flips[..., None], -1).reshape(2, 2, 32)
        hidden = rng.random((8, 4, 32, 2)) < 0.41
        selected, answers, p = simulate(coins, hidden)
        self.assertEqual(selected.shape, (8, 2, 2, 32))
        self.assertEqual(p.shape, (*selected.shape, 2))
        np.testing.assert_array_equal((selected >= 0).reshape(-1, 2).sum(1), 1)
        np.testing.assert_array_equal(selected[0], coins)
        for rule, i, j in np.ndindex(8, 2, 2):
            key = (rule, i, j)
            s, a, q = reference(coins[i, j], hidden[rule, i * 2 + j], rule)
            np.testing.assert_array_equal(selected[key], s)
            np.testing.assert_array_equal(answers[key], a)
            np.testing.assert_allclose(p[key], q, rtol=0, atol=1e-14)
            paid = s[s >= 0]
            if rule in (1, 2, 3, 4, 6):
                self.assertEqual(paid[0], flips[i, j, 0])
            if rule == 1:
                np.testing.assert_array_equal(paid[1:], 1 - paid[:-1])
            if rule >= 6:
                self.assertFalse(any(len(set(paid[k : k + 4])) == 1 for k in range(13)))
        self.assertTrue((1 - 2 * p < 0).any())

    def test_cap_and_last_request_have_priority_over_gain(self):
        # Gaps do not interrupt the streak of paid checks.
        coins = np.array([[-1, 0, 0, -1, -1, 0, -1, 0, 0, -1, -1, 0]])
        hidden = np.zeros((8, 1, 12, 2), bool)

        def prefer_zero(m, *args, **kwargs):
            out = np.zeros_like(m)
            out[..., 0] = 1
            return out, out.copy()

        with patch.object(online, "gains", side_effect=prefer_zero):
            sel = simulate(coins, hidden)[0][:, 0, coins[0] >= 0]
        for i in (4, 5):
            np.testing.assert_array_equal(sel[i], [0, 0, 0, 0, 0, 1])
        for i in (6, 7):
            np.testing.assert_array_equal(sel[i], [0, 0, 0, 1, 0, 1])
        with patch.object(
            online,
            "gains",
            side_effect=lambda m, *a, **kw: (np.zeros_like(m), np.zeros_like(m)),
        ):
            sel = simulate(np.where(coins < 0, -1, 1), hidden)[0][:, 0, coins[0] >= 0]
        for i in (1, 4, 5, 6, 7):
            np.testing.assert_array_equal(sel[i], [1, 0, 1, 0, 1, 0])

    def test_only_own_paid_answers_affect_future_predictions(self):
        coins = np.array([[1, -1, 0, -1, -1, 1, 0, -1], [0, -1, 0, -1, -1, 0, 1, -1]])
        hidden = np.zeros((8, 2, 8, 2), bool)
        sel, ans, p = simulate(coins, hidden)
        # Perturb all hidden information that none of the corresponding
        # individual trajectories paid for, including unavailable steps.
        ignored = sel[..., None] != np.arange(2)
        for old, new in zip((sel, ans, p), simulate(coins, ignored), strict=True):
            np.testing.assert_array_equal(old, new)
        hidden[5, 1, 2, sel[5, 1, 2]] = True
        changed, reply, p2 = simulate(coins, hidden)
        np.testing.assert_array_equal(changed[:, :, :3], sel[:, :, :3])
        np.testing.assert_array_equal(p2[:, :, :3], p[:, :, :3])
        self.assertNotEqual(reply[5, 1, 2], ans[5, 1, 2])
        self.assertGreater(p2[5, 1, 3, sel[5, 1, 2]], p[5, 1, 3, sel[5, 1, 2]])
        other = np.ones((8, 2), bool)
        other[5, 1] = False
        for before, after in zip((sel, ans, p), (changed, reply, p2), strict=True):
            np.testing.assert_array_equal(before[other], after[other])

    def test_observer_exposes_only_one_bit_in_chronological_order(self):
        available = np.array([[True, False], [False, True]])
        hidden = np.array(
            [[[True, False], [True, True]], [[True, True], [False, True]]]
        )
        check = online.observer(hidden, available)
        first = np.array([0, -1])
        self.assertRaises(ValueError, check, 1, np.array([-1, 0]))
        for invalid in (
            np.array([0, 1]),
            np.array([-1, -1]),
            np.array([2, -1]),
            first[:1],
        ):
            self.assertRaises(ValueError, check, 0, invalid)
        np.testing.assert_array_equal(check(0, first), [1, -1])
        self.assertRaises(ValueError, check, 0, np.array([1, -1]))
        np.testing.assert_array_equal(check(1, np.array([-1, 0])), [-1, 0])
        self.assertRaises(ValueError, online.observer, hidden.astype(int), available)
        self.assertRaises(ValueError, online.observer, hidden[..., 0], available)

    def test_bad_budget_and_replies(self):
        bank = online.Bank(A, B)
        for coins in ([[0, 0]], [[-1, -1]], [[0, -1, -1, 2]], [[0, -1, 0]]):
            self.assertRaises(
                ValueError, online.acquire, np.asarray(coins), None, bank, SETTING
            )
        coins = np.array([[1, -1]])
        for invalid in (np.zeros((1, 1)), np.full((8, 1), 2), np.full((8, 1), -1)):
            self.assertRaises(
                ValueError,
                online.acquire,
                coins,
                lambda t, s, x=invalid: x,
                bank,
                SETTING,
            )
