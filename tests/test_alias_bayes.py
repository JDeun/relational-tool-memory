import itertools
import math
import unittest

import numpy as np
from alias_bayes import (
    evidence,
    fit,
    fit_mixture,
    permutations,
    posterior,
    posterior_mixture,
)


def likelihood(x, order, rate):
    """Explicitly enumerate the random replacement branch, including collisions."""
    n = len(order)
    return math.prod(
        (1 - rate) * row[role] + sum(rate / n * bit for bit in row)
        for event in x
        for role, row in zip(order, event, strict=True)
    )


def brute(old, recent, rate, swap):
    n = old.shape[-1]
    orders = list(itertools.permutations(range(n)))
    before = [likelihood(old, p, rate) for p in orders]
    after = [likelihood(recent, q, rate) for q in orders]
    masses = []
    for q, now in zip(orders, after, strict=True):
        total = 0.0
        for p, prev in zip(orders, before, strict=True):
            distance = sum(i != j for i, j in zip(p, q, strict=True))
            transition = {0: 1 - swap, 2: swap / math.comb(n, 2)}.get(distance, 0)
            total += prev * transition * now / len(orders)
        masses.append(total)
    return np.array(masses)


def fixture(n):
    old = np.stack([np.eye(n), np.eye(n) + np.roll(np.eye(n), 1, axis=0)])
    old[0, 0] = 1
    new = np.eye(n)
    new[[1, 2]] = new[[2, 1]]
    new[-1] = 1
    return old.astype(bool), new[None].astype(bool)


class TestBayes(unittest.TestCase):
    def test_mixture_weights_include_observation_evidence(self):
        old, new = fixture(4)
        params = np.array([[0.48, 0.07, 0.52], [0.52, 0.46, 0.13]])
        exact = sum(a * brute(old, new, r, s) for a, r, s in params)
        integrated = posterior_mixture(old[None], new[None], params)[0]
        np.testing.assert_allclose(integrated, exact / exact.sum(), rtol=1e-13)
        naive = sum(a * posterior(old[None], new[None], r, s)[0] for a, r, s in params)
        self.assertGreater(np.abs(integrated - naive).max(), 0.01)

    def test_mixture_fit_ignores_padding(self):
        x, y = fixture(4)
        old = np.stack([x, x[:, ::-1], x[:, :, ::-1]])
        new = np.stack([y, y[:, ::-1], np.ones_like(y)])
        truth = np.array([0, 6, 9])
        result = fit_mixture(old, new, truth)
        self.assertEqual(result.shape, (2, 3))
        self.assertTrue(np.all((result > 0) & (result < 1)))
        self.assertAlmostEqual(result[:, 0].sum(), 1)
        padded = np.concatenate([old, np.ones_like(new)], axis=1)
        np.testing.assert_allclose(result, fit_mixture(padded, new, truth), atol=1e-14)
        np.testing.assert_allclose(posterior_mixture(old, new, result).sum(axis=1), 1.0)

    def test_enumeration(self):
        for n in (4, 5):
            old, new = fixture(n)
            self.assertEqual(
                permutations(n).tolist(),
                list(map(list, itertools.permutations(range(n)))),
            )
            for rate, swap in [(0.17, 0.31), (0, 1), (0.25, 0), (1, 0.5)]:
                expected = brute(old, new, rate, swap)
                args = (old[None], new[None], rate, swap)
                np.testing.assert_allclose(
                    evidence(*args), [expected.sum()], rtol=2e-13
                )
                np.testing.assert_allclose(
                    posterior(*args)[0], expected / expected.sum(), rtol=2e-13
                )

    def test_permutation(self):
        n = 5
        old, new = fixture(n)
        old = np.stack([old, old[:, ::-1]])
        new = np.stack([new, new])
        roles = [2, 4, 3, 0, 1]
        rows = [1, 4, 3, 2, 0]

        def rename(x):
            return x[:, ::-1, rows][:, :, :, roles]

        codes = permutations(n)
        indices = {tuple(row): i for i, row in enumerate(codes)}
        target = np.array(
            [indices[tuple(r)] for r in np.argsort(roles)[codes[:, rows]]]
        )
        original = old, new, 0.05, 0.48
        renamed = rename(old), rename(new), 0.05, 0.48
        np.testing.assert_array_equal(evidence(*original), evidence(*renamed))
        np.testing.assert_array_equal(
            posterior(*original), posterior(*renamed)[:, target]
        )
        truth = np.array([1, 14])
        np.testing.assert_allclose(
            fit(old, new, truth), fit(*renamed[:2], target[truth]), atol=1e-13
        )

    def test_identical_roles(self):
        x = np.ones((1, 2, 4, 4))
        # With one visible response shared by two roles, the conditional replacement
        # likelihood is 1/2 regardless of the mismatch rate.
        x[0, 1, 0] = [0, 0, 1, 1]
        p = posterior(x, x[:, :0], 0.2, 0.0)[0]
        np.testing.assert_allclose(evidence(x, x[:, :0], 0.2, 0.0), [0.5])
        self.assertAlmostEqual(p[permutations(4)[:, 0] >= 2].sum(), 0.9)
        self.assertAlmostEqual(p.max() / p.min(), 9.0)
        np.testing.assert_allclose(fit(x, x[:, :0], [4]), fit(x[:, 1:], x[:, :0], [4]))

    def test_em_against_latent_enumeration(self):
        # Independent E-step over all predecessors and individual random draws.
        old, new = fixture(4)
        truth = 6
        orders = list(itertools.permutations(range(4)))
        current = orders[truth]
        rate, swap = 0.20, 0.50
        for _ in range(32):
            terms = []
            for order in orders:
                differences = sum(i != j for i, j in zip(order, current, strict=True))
                if differences not in (0, 2):
                    continue
                w = 1 - swap if differences == 0 else swap / 6
                hidden = []
                for phase, mapping in ((old, order), (new, current)):
                    for event in phase:
                        for role, row in zip(mapping, event, strict=True):
                            if row.all():
                                continue
                            random_success = sum(rate / 4 for hit in row if hit)
                            mass = random_success + (1 - rate) * row[role]
                            hidden.append(random_success / mass)
                            w *= mass
                terms.append((w, sum(hidden), int(order != current)))
            norm = sum(w for w, _, _ in terms)
            rate = (1 + sum(w * x for w, x, _ in terms) / norm) / (2 + len(hidden))
            swap = (1 + sum(w * s for w, _, s in terms) / norm) / 3
        np.testing.assert_allclose(
            fit(old[None], new[None], [truth]), [rate, swap], atol=1e-14, rtol=0
        )

    def test_no_information_and_impossible(self):
        old = np.ones((514, 1, 4, 4))
        absent = old[:, :0]
        p = posterior(old, absent, 0, 1)
        np.testing.assert_allclose(p, np.full_like(p, 1 / 24))
        np.testing.assert_allclose(evidence(old, absent, 0, 1), 1)
        bad = old[:1].copy()
        bad[0, 0, 0] = 0
        np.testing.assert_array_equal(evidence(bad, bad, 0.1, 0.5), [0])
        self.assertRaises(ValueError, posterior, bad, bad, 0.1, 0.5)
        self.assertRaises(ValueError, fit, bad, bad, [0])
