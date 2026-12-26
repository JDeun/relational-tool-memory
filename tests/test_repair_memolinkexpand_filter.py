"""Synthetic R8152 tests with a separate enumerator of all 32 worlds."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memolinkexpand_filter import _condition, infer


def target(s, r):
    def hit(x):
        return (r >> {1: 1, 2: 2, 3: 0}[x]) & 1 if x else 0

    return 2 * hit(s) + hit([0, 2, 1, 3][s])


LABELS = np.array(
    [
        [target(s if future == 0 else future, r) for s in range(4) for r in range(8)]
        for future in range(4)
    ]
)
BITS = (np.arange(32)[:, None] >> np.arange(4, -1, -1)) & 1


def prior(arm):
    old = np.zeros(8)
    old[[5, 3, 0]] = [0.5, 0.25, 0.25]
    if arm == 3:
        return old
    if arm == 2:
        return np.full(8, 0.125)
    return np.where(old > 0, 0.75 * old, 0.05)


def outcomes(mass):
    return np.array([np.bincount(row, weights=mass, minlength=4) for row in LABELS])


def best(scores):
    return np.flatnonzero(scores >= max(scores) - 1e-12)[0]


def replay(p, world, arm):
    compatible = np.ones(32, bool)
    probes = []
    for t in range(4):
        mass = np.outer(p, prior(arm)).ravel() * compatible
        if mass.sum() == 0:
            mass = np.repeat(p, 8) * compatible
        mass /= mass.sum()
        if t == 3:
            break
        if arm < 4:
            scores = np.full(5, -1.0)
            for probe in range(5):
                if probe in probes:
                    continue
                payoff = sum(
                    outcomes(mass * (BITS[:, probe] == bit)).max(1) for bit in (0, 1)
                )
                scores[probe] = (
                    payoff[0] if arm == 1 else (payoff[0] + payoff[1:].mean()) / 2
                )
            chosen = best(scores)
        else:
            chosen = list(combinations(range(5), 3))[arm - 4][t]
        compatible &= BITS[:, chosen] == BITS[world, chosen]
        probes.append(chosen)
    predictions = [best(row) for row in outcomes(mass)]
    novel = not compatible.reshape(4, 8)[:, [0, 3, 5]].any()
    return probes, predictions, mass.reshape(4, 8).sum(0), novel


class TestLinkExpand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prob = np.random.default_rng(937).dirichlet(np.ones(4), size=8192)
        cls.prob[:32] = 0.25
        cls.truth = BITS[np.arange(8192) % 32]
        cls.calls = []

        def reveal(t, q):
            if t != len(cls.calls) or q.shape != (8192, 14):
                raise AssertionError("Expected a single batch per step")
            cls.calls.append(q.copy())
            return np.take_along_axis(cls.truth, q, axis=1)

        cls.x = infer(cls.prob, reveal)

    def test_legal_checks(self):
        x = self.x
        self.assertEqual(len(self.calls), 3)
        np.testing.assert_array_equal(x["probe"], np.stack(self.calls, axis=2))
        self.assertTrue((np.diff(np.sort(x["probe"], axis=-1), axis=-1) > 0).all())
        np.testing.assert_array_equal(
            x["answer"], self.truth[np.arange(8192)[:, None, None], x["probe"]]
        )
        np.testing.assert_allclose(x["posterior"].sum(2), 1, rtol=0, atol=1e-14)
        # The last fixed schedule probes every rule bit, identifying the rule.
        np.testing.assert_array_equal(
            x["novel"][:, 13], ~np.isin(np.arange(8192) % 8, (0, 3, 5))
        )
        np.testing.assert_array_equal(
            x["posterior"][:, 13], np.eye(8)[np.arange(8192) % 8]
        )
        np.testing.assert_array_equal(
            x["future"][:, 13], LABELS[1:, np.arange(8192) % 32].T
        )

    def test_against_all_worlds(self):
        x = self.x
        for row, arm in np.ndindex(48, 14):
            probes, prediction, weights, novel = replay(self.prob[row], row % 32, arm)
            np.testing.assert_array_equal(x["probe"][row, arm], probes)
            self.assertEqual(x["current"][row, arm], prediction[0])
            np.testing.assert_array_equal(x["future"][row, arm], prediction[1:])
            np.testing.assert_allclose(
                x["posterior"][row, arm], weights, atol=1e-14, rtol=0
            )
            self.assertEqual(x["novel"][row, arm], novel)

    def test_forced_contradiction_restarts_with_all_observations(self):
        # A greedy old-only prior can avoid contradictory probes. Exercise
        # the update itself with forced evidence 10 -> 1 and 11 -> 0.
        state = np.full((1, 14, 4), 0.25)
        possible = np.ones((1, 14, 8), bool)
        for question, reply in ((2, 1), (4, 0)):
            state, post, novel = _condition(
                state, possible, np.full((1, 14), question), np.full((1, 14), reply)
            )
        self.assertTrue(novel.all())
        np.testing.assert_array_equal(post[0, 3], [0, 0, 0, 0, 0.5, 0, 0.5, 0])
        state, post, novel = _condition(
            state, possible, np.full((1, 14), 3), np.ones((1, 14), int)
        )
        np.testing.assert_array_equal(post[0, 3], np.eye(8)[6])

    def test_no_future_access_and_invalid_data(self):
        def reveal(t, q):
            return self.x["answer"][:, :, t] ^ (t == 2)

        changed = infer(self.prob, reveal)
        np.testing.assert_array_equal(changed["probe"], self.x["probe"])
        self.assertTrue((changed["posterior"] != self.x["posterior"]).any())
        with self.assertRaises(ValueError):
            infer(self.prob, lambda t, q: np.full_like(q, 2))
        with self.assertRaises(ValueError):
            infer(2 * self.prob, None)
