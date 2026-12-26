"""Independent checks of R5627's six-state oracle, without trained heads."""

import unittest
from fractions import Fraction
from itertools import product

import numpy as np
import rtm_carry_online_budget_confirmation_source_changepoint as m

# Each entry gives the three segment classes in chronological order.
# Axes are timing (unchanged, after 1, after 2) and current risk (low, high).
PATHS = (
    ((0, 0, 0), (1, 1, 1)),
    ((1, 0, 0), (0, 1, 1)),
    ((1, 1, 0), (0, 0, 1)),
)
PRIOR = np.array([[2, 2], [1, 1], [1, 1]]) / 8


def counts(p):
    """Sixteen independent Bernoulli trials by exact convolution."""
    law = [Fraction(1)]
    for _ in range(16):
        law = [a * (1 - p) + b * p for a, b in zip([*law, 0], [0, *law], strict=True)]
    return law


def reference():
    checks = [counts(p) for p in (Fraction(1, 2), Fraction(9, 10))]
    segment = []
    for hazard in (Fraction(1, 8), Fraction(1, 5)):
        mismatch = sum(
            checks[old][u] * checks[new][v] * (hazard if old != new else 1 - hazard) / 2
            for old, new in product(range(2), repeat=2)
            for u, v in product(range(17), repeat=2)
            if (u >= 12) != (v >= 12)
        )
        segment.append(np.array(counts(mismatch), dtype=float))
    grid = np.array(list(product(range(17), repeat=3)))
    joint = np.empty((len(grid), 3, 2))
    for time, current in product(range(3), range(2)):
        a, b, c = (segment[bit] for bit in PATHS[time][current])
        likelihood = np.multiply.outer(np.multiply.outer(a, b), c)
        joint[:, time, current] = PRIOR[time, current] * likelihood.ravel()
    return grid, joint, np.log(segment[1] / segment[0])[grid]


class ChangepointReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid, cls.joint, cls.z = reference()
        cls.mass = cls.joint.sum((1, 2))
        cls.exact = cls.joint / cls.mass[:, None, None]

    def test_every_joint_atom_and_prior(self):
        grid, joint = m.population()
        np.testing.assert_array_equal(grid, self.grid)
        self.assertEqual(joint.shape, (4913, 3, 2))
        self.assertTrue((joint > 0).all())
        # Relative checks ensure mistakes on rare grid corners are visible.
        np.testing.assert_allclose(joint, self.joint, atol=0, rtol=1e-12)
        np.testing.assert_allclose(joint.sum(0), PRIOR, atol=1e-13, rtol=0)

    def test_normalized_oracle_and_symmetries(self):
        z = self.z.reshape(17, 17, 17, 3)
        q = m.posterior(z)
        self.assertEqual(q.shape, (17, 17, 17, 3, 2))
        np.testing.assert_allclose(q.sum((-1, -2)), 1, rtol=0, atol=1e-14)
        np.testing.assert_allclose(q.reshape(-1, 3, 2), self.exact, rtol=1e-12, atol=0)
        reversed_z = -z
        np.testing.assert_allclose(
            m.posterior(reversed_z), q[..., ::-1], rtol=1e-12, atol=0
        )
        np.testing.assert_array_equal(m.posterior(-reversed_z), q)
        np.testing.assert_allclose(m.posterior(np.zeros(3)), PRIOR, rtol=0, atol=1e-15)

    def test_oracle_terms_and_count_reversal(self):
        terms = m.oracle()
        z = m.segment(terms, self.grid)
        np.testing.assert_allclose(z, self.z, rtol=0, atol=1e-14)
        reversed_grid = 16 - self.grid
        # Counts reflect about 8. Their likelihood ratios have a nonzero
        # offset, so this transformation differs from swapping class labels.
        altered = m.segment(terms, reversed_grid)
        self.assertGreater(np.abs(altered + z).max(), 1)
        np.testing.assert_allclose(
            m.posterior(altered), self.exact[::-1], rtol=1e-12, atol=0
        )
        np.testing.assert_array_equal(m.segment(terms, 16 - reversed_grid), z)

    def test_timing_orientation_and_extreme_evidence(self):
        z = 1000.0 * (2 * np.asarray(PATHS) - 1)
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            p = m.posterior(z)
        # All six limiting paths must select the intended timing and class.
        np.testing.assert_allclose(p.reshape(6, 6), np.eye(6), atol=1e-14, rtol=0)
        # Only the newest segment is informative. Its direction identifies
        # the current class without changing the marginal timing prior.
        q = m.posterior(np.array([0.0, 0.0, np.log(3.0)]))
        np.testing.assert_allclose(q.sum(0), [0.25, 0.75], atol=1e-14, rtol=0)
        np.testing.assert_allclose(q.sum(1), [0.5, 0.25, 0.25], atol=1e-14, rtol=0)

    def test_binary_and_three_class_risk_decompositions(self):
        current = self.exact[:, :, 1].sum(1)
        timing = self.exact.sum(2)
        floor = np.array(
            [
                self.mass @ (current * (1 - current)),
                self.mass @ (1 - (timing**2).sum(1)),
            ]
        )
        oracle = m.posterior(self.z)
        prior = np.broadcast_to(PRIOR, oracle.shape)
        for z in (self.z.sum(1), self.z[:, -1]):
            high = 1 / (1 + np.exp(-z))
            self.assertGreater(self.mass @ (high - current) ** 2, 0)
        for j, p in enumerate((oracle, prior, m.posterior(-self.z))):
            high, when = p[:, :, 1].sum(1), p.sum(2)
            # Direct losses condition on the actual binary and three-class
            # labels. The timing score is a sum over classes, not a mean.
            binary = (high[:, None] - np.arange(2)) ** 2
            multiclass = ((when[:, None, :] - np.eye(3)) ** 2).sum(2)
            risk = np.array(
                [
                    (self.joint * binary[:, None, :]).sum(),
                    (self.joint * multiclass[:, :, None]).sum(),
                ]
            )
            regret = np.array(
                [
                    self.mass @ (high - current) ** 2,
                    self.mass @ ((when - timing) ** 2).sum(1),
                ]
            )
            np.testing.assert_allclose(risk, floor + regret, rtol=0, atol=1e-14)
            if j == 0:
                np.testing.assert_allclose(risk, floor, rtol=0, atol=1e-14)
            elif j == 1:
                np.testing.assert_allclose(risk, [0.25, 0.625], rtol=0, atol=1e-14)
                self.assertTrue((risk > floor).all())
            else:
                self.assertGreater(risk[0], floor[0])
                self.assertAlmostEqual(risk[1], floor[1])
