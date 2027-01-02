"""Synthetic checks for the offline R8251 decision rule."""

import itertools
import unittest

import numpy as np
from rtm_repair_memobranchrisk_choose import choose


def _rules(s):
    q, main, partner = s // 4, s // 2 % 2, s % 2
    return [
        bit
        for value in (q, main, partner, main == partner)
        for bit in (1 - value, value)
    ]


RULES = np.array([_rules(s) for s in range(8)], bool)


def _events():
    mass = np.zeros((2, 4, 2, 2))
    for e, switch in enumerate((0.02, 0.5)):
        for old, new in itertools.product((0.9, 0.1), repeat=2):
            for a, b, c, f, r in itertools.product(range(2), repeat=5):
                weight = 0.5 * (switch if old != new else 1 - switch)
                for bit, prob in zip(
                    (a, b, c, f, r), (old, old, old, new, new), strict=True
                ):
                    weight *= prob if bit else 1 - prob
                mass[e, a + b + c, f, r] += weight
    return mass


def _inputs():
    rng = np.random.default_rng(40061)
    states = rng.random((2, 128, 8)).argsort(-1)
    choice = rng.integers(8, size=(2, 128))
    scores = rng.normal(size=(2, 128, 2, 8, 8, 8)).astype(np.float32)
    scores[:, :, 1, :, 7] = scores[:, :, 0, :, 7]
    picks = rng.integers(8, size=(2, 128, 3, 26))
    table = np.take_along_axis(RULES[states][:, :, None], picks[:, :, :, None], axis=-1)
    table[..., 0] = False
    return scores, states, choice, table


class BranchRiskTest(unittest.TestCase):
    def test_against_scalar_enumeration(self):
        scores, states, choice, table = _inputs()
        h = choose(scores, states, choice, table)
        mass = _events()
        np.testing.assert_allclose(h["mass"], mass, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(h["outcome"], RULES[states])
        self.assertEqual(h["outcome"].dtype, np.bool_)
        self.assertEqual(h["prior"].dtype, np.float64)
        self.assertEqual(h["route"].dtype, np.uint8)
        self.assertEqual(h["mapRule"].dtype, np.uint8)
        self.assertEqual(h["route"].shape, (2, 2, 128, 4, 2, 2, 26))
        self.assertEqual(h["mapRule"].shape, (2, 2, 128, 4, 2, 2))
        for model, word in ((0, 2), (1, 119)):
            rows = states[model, word]
            s = choice[model, word]
            idx = list(rows).index(s)
            prior = np.exp(scores[model, word, 1, idx, 7].astype(float))
            prior /= prior.sum()
            np.testing.assert_allclose(
                h["prior"][model, word], prior, atol=1e-15, rtol=0
            )
            matches = np.zeros((26, 3, 8))
            for reader, path, k in np.ndindex(26, 3, 8):
                matches[reader, path, k] = all(
                    table[model, word, path, j, reader] == RULES[state, k]
                    for j, state in enumerate(rows)
                    if j != idx
                )
            for e, a, b, r in np.ndindex(2, 4, 2, 2):
                event = (e, model, word, a, b, r)
                p = np.array(
                    [prior[k] * mass[e, a, b, int(RULES[s, k] == r)] for k in range(8)]
                )
                p /= p.sum()
                self.assertEqual(h["mapRule"][event], p.argmax())
                values = matches @ p
                expected = [max((0, 1 + r, 2 - r), key=v.__getitem__) for v in values]
                np.testing.assert_array_equal(h["route"][event], expected)

    def test_only_probe_prior_and_unprobed_actions_matter(self):
        scores, states, choice, table = _inputs()
        expected = choose(scores, states, choice, table)
        probe = states == choice[..., None]
        table ^= probe[:, :, None, :, None]
        scores[:, :, :, :, :7] = 345.0
        scores[:, :, :, :, 7] += 123.0 * (~probe)[:, :, None, :, None]
        actual = choose(scores, states, choice, table)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])

    def test_ties_and_unmatched_paths(self):
        scores, states, choice, table = _inputs()
        choice.fill(0)
        scores = np.zeros_like(scores, dtype=float)
        scores[:, :, :, :, 7, 2] = 2e-12
        table.fill(False)
        table[:, :, :, :, 1] = RULES[states][:, :, None, :, 0]
        table[:, :, 1:, :, 2] = RULES[states][:, :, None, :, 0]
        table[:, :, 2, :, 3] = RULES[states][..., 0]
        table[:, :, 0, :, 4] = RULES[states][..., 0]
        table[:, :, 1, :, 4] = RULES[states][..., 2]
        h = choose(scores, states, choice, table)
        for r in (0, 1):
            np.testing.assert_array_equal(h["mapRule"][1, :, :, :, 1, r], 1 - r)
            np.testing.assert_array_equal(h["mapRule"][1, :, :, :, 0, r], r)
            for reader, want in enumerate((0, 0, 1 + r, 2, 0)):
                np.testing.assert_array_equal(h["route"][..., r, reader], want)
        scores[:, :, :, :, 7, 2] = 1e-10
        h = choose(scores, states, choice, table)
        np.testing.assert_array_equal(h["mapRule"][1, :, :, :, 1, 1], 2)
        np.testing.assert_array_equal(h["route"][1, :, :, :, 1, 1, 4], 1)

    def test_reject_invalid_inputs(self):
        scores, states, choice, table = _inputs()
        with self.assertRaises(ValueError):
            choose(scores, states, choice, table.astype(int))
        with self.assertRaises(ValueError):
            choose(scores, states, choice + 8, table)
        with self.assertRaises(ValueError):
            choose(scores, states * 0, choice, table)
        scores[0, 0, 0, 0, 7, 0] += 2
        with self.assertRaises(ValueError):
            choose(scores, states, choice, table)
