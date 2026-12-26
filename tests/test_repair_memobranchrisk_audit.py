"""Analytical branch risks for flat and concentrated synthetic prior odds."""

import unittest
from math import comb

import numpy as np
from rtm_repair_memobranchrisk_audit import audit


def _mass():
    # Sum the old audit counts as a binomial, then condition on the new regime.
    out = np.zeros((2, 4, 2, 2))
    for i in range(4):
        good = comb(3, i) * 0.9**i * 0.1 ** (3 - i) / 2
        bad = comb(3, i) * 0.1**i * 0.9 ** (3 - i) / 2
        for env, d in enumerate((0.02, 0.5)):
            a = (1 - d) * good + d * bad
            b = (1 - d) * bad + d * good
            out[env, i] = a * np.outer([0.1, 0.9], [0.1, 0.9]) + b * np.outer(
                [0.9, 0.1], [0.9, 0.1]
            )
    return out


def _fixture():
    rng = np.random.default_rng(425)
    states = np.array([rng.permutation(8) for _ in range(256)]).reshape(2, 128, 8)
    choice = rng.integers(8, size=(2, 128))
    profiles = np.array(
        [
            [int(c) for c in s]
            for s in (
                "11110000",
                "00001111",
                "11001100",
                "00110011",
                "10101010",
                "01010101",
                "01100110",
                "10011001",
            )
        ],
        dtype=bool,
    )
    outcome = profiles.T[states]
    at_probe = states == choice[..., None]
    scores = rng.normal(size=(2, 128, 2, 8, 8, 8)).astype(np.float32)
    # A nearly tied positive pair rule should not outrank the first
    # matching quantity rule on model zero. Model one always prefers q-.
    prior = np.ones((2, 128, 8))
    prior[0, :, 7] += 1e-13
    prior[1, :, 0] = 256
    scores = scores.astype(np.float64)
    scores[:, :, 0, :, 7][at_probe] = np.log(prior.reshape(-1, 8))
    scores[:, :, 1, :, 7] = scores[:, :, 0, :, 7]
    prior /= prior.sum(axis=-1, keepdims=True)
    table = np.zeros((2, 128, 3, 8, 26), dtype=bool)
    # Reader zero chooses the signed quantity rule matching each branch.
    # Reader one always ties. Reader two ties on the two non-skip branches.
    # Reader three already gives the zero-reply profile when it skips.
    q_negative = choice < 4
    for r in (0, 1):
        table[:, :, 1 + r, :, 0] = outcome[..., 0] ^ ((q_negative != r)[..., None])
        table[:, :, 1 + r, :, 2] = outcome[..., 4]
    table[..., 1] = outcome[:, :, None, :, 0]
    table[..., 3] = table[..., 0]
    table[:, :, 0, :, 3] = table[:, :, 1, :, 0]
    # Invert every probe answer to expose accidental eight-state scoring.
    table ^= at_probe[:, :, None, :, None]

    mass = _mass()
    route = np.zeros((2, 2, 128, 4, 2, 2, 26), dtype=np.uint8)
    rule = np.zeros(route.shape[:-1], dtype=np.uint8)
    for env, i, j, r in np.ndindex(2, 4, 2, 2):
        best = np.array(q_negative, dtype=np.uint8)
        best[0] = r if mass[env, i, j, 1] > mass[env, i, j, 0] else 1 - r
        rule[env, :, :, i, j, r] = q_negative != best
        route[env, :, :, i, j, r, 0] = 1 + best
        route[env, :, :, i, j, r, 2] = 1 + r
        route[env, :, :, i, j, r, 3] = 2 * best
    h = {
        "prior": prior,
        "outcome": outcome,
        "mass": mass,
        "route": route,
        "mapRule": rule,
    }
    return scores, states, choice, table, h


class BranchRiskAuditTest(unittest.TestCase):
    def test_risk_prior_and_tie_priority(self):
        args = _fixture()
        result = audit(*args)
        self.assertEqual(set(result), set(args[-1]))
        np.testing.assert_allclose(result["mass"].sum(axis=(1, 2, 3)), 1)
        np.testing.assert_allclose(result["prior"].sum(axis=2), 1)
        np.testing.assert_array_equal(result["route"][..., 1], 0)
        np.testing.assert_array_equal(result["mapRule"][:, 1], 0)
        # At a full redraw only the fresh audit says whether to invert.
        np.testing.assert_array_equal(result["route"][1, 0, :, :, 0, 0, 0], 2)
        np.testing.assert_array_equal(result["route"][1, 0, :, :, 1, 0, 0], 1)

    def test_unused_entries_cannot_change_decisions(self):
        scores, states, choice, table, h = _fixture()
        unused = states != choice[..., None]
        scores[..., :7, :] = 29
        for branch in (0, 1):
            scores[:, :, branch, :, 7][unused] = -21
        table ^= ~unused[:, :, None, :, None]
        audit(scores, states, choice, table, h)

    def test_corrupt_claims(self):
        args = _fixture()
        for key, value in args[-1].items():
            changed = value.copy()
            if value.dtype.kind == "b":
                changed.flat[0] = not changed.flat[0]
            else:
                changed.flat[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit(*args[:-1], {**args[-1], key: changed})

    def test_bad_inputs(self):
        scores, states, choice, table, h = _fixture()
        with self.assertRaises(ValueError):
            audit(scores, states % 7, choice, table, h)
        with self.assertRaises(ValueError):
            audit(scores, states, choice + 8, table, h)
        with self.assertRaises(ValueError):
            audit(scores, states, choice, table[..., :-1], h)
        scores[0, 1, 1, 0, 7, 2] += 1
        with self.assertRaises(ValueError):
            audit(scores, states, choice, table, h)
