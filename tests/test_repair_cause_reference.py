"""Independent enumeration of 20 causes and two source reliabilities."""

import unittest
from fractions import Fraction
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np


def reference(past_x, past_y, target_x, episode, audited, action=None, receipt=None):
    """Return the target posterior and four *pre-intervention* variance reductions."""
    past_x, past_y, target_x = map(np.asarray, (past_x, past_y, target_x))
    if past_x.shape != (4, 4) or past_y.shape != (4,) or target_x.shape != (4,):
        raise ValueError("expected four historical settings and a four-bit target")
    for bits in (past_x, past_y, target_x):
        if not np.isin(bits, (0, 1)).all():
            raise ValueError("nonbinary settings or observations")
    if not np.isscalar(episode) or episode not in (0, 1):
        raise ValueError("invalid episode")
    if not isinstance(audited, Integral) or not 0 <= audited <= 4:
        raise ValueError("invalid audit count")
    if (action is None) != (receipt is None):
        raise ValueError("provide both the intervention and its receipt")
    if action is not None and (
        not isinstance(action, Integral)
        or not 0 <= action < 4
        or not np.isscalar(receipt)
        or receipt not in (0, 1)
    ):
        raise ValueError("invalid intervention or receipt")

    # Exact integer masses indexed by intervention, response and target.
    # A single literal has prior 1/16, an XOR 1/24, hence weights 3:2.
    # The two equally likely reliabilities share the same denominator.
    tables = [[[0, 0], [0, 0]] for _ in range(4)]
    k = int(audited)
    for width, prior in ((1, 3), (2, 2)):
        for subset in combinations(range(4), width):
            for flip in (0, 1):
                truth = (sum(int(target_x[i]) for i in subset) + flip) % 2
                matches = sum(
                    (sum(int(row[i]) for i in subset) + flip) % 2 == int(y)
                    for row, y in zip(past_x, past_y, strict=True)
                )
                # Common factors 10^-4 and 5^-5 cancel in all posteriors.
                for r in (4, 1):
                    audits = comb(4, k) * r**k * (5 - r) ** (4 - k)
                    episode_mass = r if truth == episode else 5 - r
                    weight = prior * 9**matches * audits * episode_mass
                    for bit in range(4):
                        observed = int(bit in subset) ^ flip
                        tables[bit][observed][truth] += weight

    no = tables[0][0][0] + tables[0][1][0]
    yes = tables[0][0][1] + tables[0][1][1]
    total = no + yes
    p = Fraction(yes, total)
    reductions = []
    for table in tables:
        # E[Var(Y | response)] = sum_r mass(r,0)*mass(r,1)/(mass(r)*total).
        remaining = sum(Fraction(a * b, (a + b) * total) for a, b in table)
        reductions.append(float(p * (1 - p) - remaining))
    if action is not None:
        a, b = tables[int(action)][int(receipt)]
        p = Fraction(b, a + b)
    return float(p), np.asarray(reductions, dtype=np.float64)


class TestRepairCauseReference(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((4, 4), dtype=int)
        self.y = np.array([0, 0, 1, 1])
        self.target = np.array([1, 0, 0, 0])

    def test_structure_priors_and_perfect_intervention(self):
        # Balanced observations and audits leave the structural priors unchanged.
        args = self.x, self.y, self.target, 0, 2
        p, gains = reference(*args)
        self.assertEqual(p, 0.5)
        # On two different one-hot settings, a single-bit cause disagrees
        # with probability 1/2 and a two-bit cause with probability 4/6.
        np.testing.assert_array_equal(gains, [0.25, 1 / 144, 1 / 144, 1 / 144])
        self.assertEqual(reference(*args, 1, 1)[0], 5 / 12)
        for receipt in (0, 1):
            after, still_before = reference(*args, 0, receipt)
            self.assertEqual(after, receipt)
            np.testing.assert_array_equal(still_before, gains)

    def test_audit_reverses_unreliable_episode(self):
        for k in range(5):
            reliable = 4**k
            unreliable = 4 ** (4 - k)
            expected = (4 * reliable + unreliable) / (5 * (reliable + unreliable))
            for episode in (0, 1):
                p, _ = reference(self.x, self.y, self.target, episode, k)
                self.assertAlmostEqual(p, expected if episode else 1 - expected)

    def test_independent_noisy_history(self):
        p, _ = reference(self.x, [0, 0, 0, 1], [0] * 4, 1, 2)
        self.assertEqual(p, 1 / 82)

    def test_polarity_and_feature_permutation(self):
        x = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 0], [1, 0, 0, 1]])
        target = np.array([1, 1, 0, 0])
        y = np.array([1, 0, 1, 1])
        perm = np.array([3, 0, 2, 1])
        for action in range(4):
            p, g = reference(x, y, target, 1, 3, action, 1)
            opposite, other = reference(x, 1 - y, target, 0, 3, action, 0)
            self.assertAlmostEqual(p + opposite, 1)
            np.testing.assert_array_equal(g, other)
            new_action = int(np.flatnonzero(perm == action)[0])
            shuffled, values = reference(
                x[:, perm], y, target[perm], 1, 3, new_action, 1
            )
            self.assertEqual(p, shuffled)
            np.testing.assert_array_equal(g[perm], values)

    def test_invalid_evidence(self):
        args = self.x, self.y, self.target, 1
        for tail in ((-1,), (5,), (1, 0), (1, None, 0), (1, 4, 0), (1, 2, 3)):
            with self.assertRaises(ValueError):
                reference(*args, *tail)
        with self.assertRaises(ValueError):
            reference(self.x + 2, self.y, self.target, 0, 1)
