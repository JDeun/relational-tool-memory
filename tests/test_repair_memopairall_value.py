"""Synthetic evidence for the two R8281 checks, including a strict past win."""

import unittest

import numpy as np
from rtm_repair_memopair_support import infer, table
from rtm_repair_memopairall_value import value


class CheckValueTest(unittest.TestCase):
    def test_balanced_current_state_can_hide_leading_rules(self):
        # The observed nearest profile 11000000 is two flips away from
        # either negative quantity or negative main change.
        observed = np.empty((1, 80, 8), int)
        observed[0, 0] = [1, 1, 0, 0, 0, 0, 0, 0]
        sim = np.zeros((1, 80))
        for k, group in zip(
            (1, 3, 5, 6), np.array_split(np.arange(1, 80), 4), strict=True
        ):
            observed[0, group] = table()[k]
            sim[0, group] = -np.log(4 * len(group)) / 16
        sim -= sim.mean()
        probe = infer(sim, observed)
        np.testing.assert_array_equal(probe["choice"], [0])
        np.testing.assert_array_equal(probe["pastChoice"], [2])
        v = value(sim, observed, probe["choice"], probe["pastChoice"])
        np.testing.assert_allclose(v, [[3 / 8, 1 / 2]], atol=1e-14, rtol=0)

    def test_strict_win_with_all_rules_and_unique_current_state(self):
        # Ten clean profiles per signed rule. The nearest is then damaged,
        # leaving nine intact examples of rule zero. All peers from each
        # group together carry the specified weight relative to the nearest.
        observed = np.repeat(table(), 10, axis=0)[None]
        observed[0, 0, 2:4] ^= 1
        group = np.array([0.01, 0.17, 0.01, 0.23, 0.01, 0.30, 0.34, 0.01])
        weights = np.repeat(group / [9, 10, 10, 10, 10, 10, 10, 10], 10)
        weights[0] = 1
        sim = np.log(weights[None]) / 16
        sim -= sim.mean()
        probe = infer(sim, observed)
        prior = group.copy()
        prior[[0, 2]] += 0.5
        prior /= prior.sum()
        balanced = np.abs(prior @ table() - 0.5) < 1e-12
        np.testing.assert_array_equal(np.flatnonzero(balanced), [0])
        v = value(sim, observed, probe["choice"], probe["pastChoice"])
        np.testing.assert_allclose(v, [[0.85 / 2.08, 1.01 / 2.08]], atol=1e-14, rtol=0)

    def test_all_reply_pairs_against_explicit_conditioning(self):
        rng = np.random.default_rng(9110)
        sim = rng.uniform(-0.25, 0.25, (8, 80))
        observed = table()[rng.integers(8, size=(8, 80))]
        observed[np.arange(8), sim.argmax(1), :2] ^= 1
        observed[0] = table()[1]
        observed[1] = 0
        choice = np.arange(8)
        past = choice[::-1]
        got = value(sim, observed, choice, past)
        self.assertEqual(got.dtype, np.float64)
        for i, (a, b) in enumerate(zip(choice, past, strict=True)):
            votes = np.exp(16 * sim[i])
            votes /= votes.sum()
            top = sim[i].argmax()
            post = []
            for pattern in observed[i]:
                err = np.count_nonzero(pattern != table(), axis=1)
                ok = err == err.min()
                post.append(ok / ok.sum())
            prior = votes @ np.array(post)
            current = sum(prior[table()[:, a] == r].max() for r in (0, 1))
            historical = 0.0
            for r in (0, 1):
                conditioned = np.array(post)
                conditioned[top, table()[:, b] != r] = 0
                probability = conditioned[top].sum()
                if probability:
                    conditioned[top] /= probability
                    historical += probability * (votes @ conditioned).max()
            np.testing.assert_allclose(
                got[i], [current, historical], atol=1e-14, rtol=0
            )
            self.assertLessEqual(got[i].max(), np.sort(prior)[-2:].sum() + 1e-12)
        np.testing.assert_allclose(got[0], [1, 1], atol=1e-14, rtol=0)

    def test_invalid_inputs(self):
        sim = np.zeros((1, 80))
        observed = np.zeros((1, 80, 8), int)
        args = [sim, observed, [0], [2]]
        for idx, bad in enumerate((sim + np.inf, observed + 2, [8], [-1])):
            x = args.copy()
            x[idx] = bad
            with self.assertRaises(ValueError):
                value(*x)
