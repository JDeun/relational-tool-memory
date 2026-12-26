"""Only synthetic beliefs. A finite enumeration serves as a test oracle."""

import unittest
from itertools import product

import numpy as np
from rtm_dispatch_choice_audit import check


def oracle(p):
    options = np.array(list(product(range(4), repeat=3)))
    losses = np.empty((len(options), 4, 4))
    for i, (probe, no, yes) in enumerate(options):
        for j, (s, t) in enumerate(product("AB", repeat=2)):
            bit = (False, s == "A", t == "A", s == t)[probe]
            action = yes if bit else no
            recovered = (s == t, s + t == "AB", s + t == "BA", False)[action]
            losses[i, :, j] = 0.06 * (probe != 0) + np.array(
                [
                    0.65 if action == 3 else 0 if recovered else penalty
                    for penalty in (1, 1, 2, 2)
                ]
            )
    cost = np.einsum("...s,afs->...fa", p, losses)
    return options[cost.argmin(-1)], cost.min(-1)


class DispatchChoiceTest(unittest.TestCase):
    def test_batched_against_enumeration(self):
        p = np.random.default_rng(5958).dirichlet(np.ones(4), size=(2, 3, 11))
        d, r = oracle(p)
        self.assertLess(check(p, d, r), 1e-13)
        self.assertLess(check(p[:, 1], d[:, 1], r[:, 1]), 1e-13)

    def test_tied_or_irrelevant_branches(self):
        p = np.array([0.0, 0.5, 0.5, 0.0])
        d = np.array([[1, 2, 1], [2, 1, 2]] * 2)
        self.assertEqual(check(p, d, np.full(4, 0.06)), 0.0)
        p = np.array([1.0, 0.0, 0.0, 0.0])
        d = np.array([[0, 0, j] for j in range(4)])
        self.assertEqual(check(p, d, np.zeros(4)), 0.0)

    def test_defer_and_swapped_answers(self):
        p = np.full(4, 0.25)
        d = np.array([[3, 1, 0], [3, 2, 0], [3, 3, 0], [3, 3, 0]])
        r = np.array([0.31, 0.31, 0.385, 0.385])
        self.assertLess(check(p, d, r), 1e-14)
        with self.assertRaises(ValueError):
            check(p, d[:, [0, 2, 1]], r)
        d[3, 1] = 2
        r[3] = 0.56
        # The stated cost is exact, but the policy is suboptimal.
        with self.assertRaises(ValueError):
            check(p, d, r)

    def test_fee_and_tolerance(self):
        p = np.array([0.0, 0.0, 1.0, 0.0])
        d, r = oracle(p)
        self.assertLess(check(p, d, r + 5e-12), 1e-11)
        with self.assertRaises(ValueError):
            check(p, d, r + 2e-11)
        d[0] = [1, 2, 0]
        with self.assertRaises(ValueError):
            check(p, d, r)

    def test_malformed(self):
        p = np.full(4, 0.25)
        d, r = oracle(p)
        for bad in (p[:-1], p * 2, p * np.nan, np.array([-0.1, 0.4, 0.4, 0.3])):
            with self.assertRaises(ValueError):
                check(bad, d, r)
        for bad in (d[:, :2], d.astype(float), d - 5, d + 4):
            with self.assertRaises(ValueError):
                check(p, bad, r)
        for bad in (r[:-1], r * np.inf, r[:, None]):
            with self.assertRaises(ValueError):
                check(p, d, bad)
