"""Synthetic R8149 checks using explicit trees over twelve possible worlds."""

import unittest
from itertools import combinations

import numpy as np
from rtm_repair_memolinkprobe_filter import infer


def worlds(prob):
    entries = []
    for state, weight in enumerate(prob):
        a, b = divmod(state, 2)
        for link, prior in enumerate((0.5, 0.25, 0.25)):
            target = (state, 2 * b + a, 0)[link]
            responses = (a, b, int(link == 0), int(link == 1))
            entries.append((weight * prior, link, target, responses))
    return entries


def compatible(entries, action, answer):
    return [row for row in entries if row[3][action] == answer]


def marginal(entries, index, size):
    return np.array([sum(w[0] for w in entries if w[index] == v) for v in range(size)])


def optimal(entries, actions, steps):
    if not steps:
        return None, max(marginal(entries, 2, 4))
    scores = {}
    for action in actions:
        remainder = [a for a in actions if a != action]
        scores[action] = sum(
            optimal(compatible(entries, action, b), remainder, steps - 1)[1]
            for b in (0, 1)
        )
    best = max(scores.values())
    tol = sum(e[0] for e in entries) * 1e-12
    return min(a for a, value in scores.items() if best - value <= tol), best


class TestLinkProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3289)
        cls.prob = rng.dirichlet(np.ones(4), size=8192)
        cls.prob[:12] = 0.25
        cls.prob[12:24] = [0.4, 0.1, 0.3, 0.2]
        cls.responses = np.array([entry[3] for entry in worlds(cls.prob[0])])[
            np.arange(8192) % 12
        ]
        cls.calls = []

        def reveal(t, choice):
            if t != len(cls.calls) or choice.shape != (8192, 8):
                raise AssertionError("Expected one batch per step")
            cls.calls.append(choice.copy())
            return np.take_along_axis(cls.responses, choice, axis=1)

        cls.out = infer(cls.prob, reveal)

    def test_budget_and_order(self):
        x = self.out
        self.assertEqual(len(self.calls), 2)
        np.testing.assert_array_equal(x["probe"], np.stack(self.calls, axis=-1))
        self.assertTrue((x["probe"][:, :, 0] != x["probe"][:, :, 1]).all())
        self.assertTrue((x["probe"][:, 0, 0] != x["probe"][:, 1, 0]).any())
        fixed = np.array(list(combinations(range(4), 2)))
        np.testing.assert_array_equal(
            x["probe"][:, 2:], np.broadcast_to(fixed, (8192, 6, 2))
        )
        np.testing.assert_array_equal(
            x["answer"], self.responses[np.arange(8192)[:, None, None], x["probe"]]
        )
        np.testing.assert_allclose(x["post"].sum(-1), 1, atol=1e-14, rtol=0)
        np.testing.assert_allclose(x["belief"].sum(-1), 1, atol=1e-14, rtol=0)

    def test_branches_and_posterior(self):
        x = self.out
        for i in range(36):
            for arm in range(8):
                entries = worlds(self.prob[i])
                actions = list(range(4))
                for t in range(3):
                    prob = marginal(entries, 2, 4)
                    prob = prob / prob.sum()
                    belief = marginal(entries, 1, 3)
                    belief = belief / belief.sum()
                    np.testing.assert_allclose(
                        x["post"][i, arm, t], prob, rtol=0, atol=1e-14
                    )
                    np.testing.assert_allclose(
                        x["belief"][i, arm, t], belief, rtol=0, atol=1e-14
                    )
                    self.assertEqual(
                        x["paths"][i, arm, t],
                        np.flatnonzero(prob.max() - prob <= 1e-12)[0],
                    )
                    if t == 2:
                        break
                    action = x["probe"][i, arm, t]
                    if arm < 2:
                        expected, _ = optimal(
                            entries, actions, 2 - t if arm == 0 else 1
                        )
                        self.assertEqual(action, expected)
                    actions.remove(action)
                    entries = compatible(entries, action, self.responses[i, action])

    def test_query_replies_do_not_influence_prior_decisions(self):
        def alternative(t, choice):
            # First replies are identical, second replies come from a
            # compatible world with the opposite unobserved state bits.
            if t == 0:
                return self.out["answer"][:, :, 0]
            return np.where(
                choice < 2, 1 - self.out["answer"][:, :, 1], self.out["answer"][:, :, 1]
            )

        changed = infer(self.prob, alternative)
        np.testing.assert_array_equal(changed["probe"], self.out["probe"])
        for key in ("post", "paths", "belief"):
            np.testing.assert_array_equal(
                changed[key][:, :, :2], self.out[key][:, :, :2]
            )
        self.assertTrue((changed["post"][:, :, 2] != self.out["post"][:, :, 2]).any())

    def test_ties_and_impossible_replies(self):
        prob = np.zeros_like(self.prob)
        prob[:, 0] = 1.0
        x = infer(prob, lambda t, c: np.zeros_like(c))
        np.testing.assert_array_equal(x["probe"][:, :2, 0], 0)
        np.testing.assert_array_equal(x["probe"][:, :2, 1], 1)
        np.testing.assert_array_equal(x["paths"], 0)
        with self.assertRaises(ValueError):
            infer(prob, lambda t, c: np.ones_like(c))
        with self.assertRaises(ValueError):
            infer(self.prob, lambda t, c: np.full_like(c, 2))
        with self.assertRaises(ValueError):
            infer(2 * self.prob, None)
