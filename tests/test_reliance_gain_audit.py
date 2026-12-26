"""Synthetic allocations with closed-form worst-case inspection gains."""

import unittest

import numpy as np
import rtm_reliance_gain_audit as audit


def _uniform():
    # With two of four labels positive, each other label has covariance
    # -1/12 with the inspected label. Report zero pulls all three down.
    scores = np.zeros((24, 6))
    prior = np.full((24, 4, 3), 0.5)
    rng = np.random.default_rng(5951)
    q = rng.uniform(0, 1, size=(2, 256))
    q[:, :4] = [[0, 0.5, 0.25, 0.75], [0, 0.5, 0.25, 0.75]]
    size = rng.uniform(-0.45, 0.45, size=(256, 24, 4))
    size[:4, :, :] = [0, 0.01, 0.2, -0.25]
    shift = size[..., None, None] * np.array([[-1.0] * 3, [1.0] * 3])
    a = (1 - 2 * q[..., None, None]) * size
    b = np.stack([3 * size**2] * 2)
    slope = a.min(axis=0)
    strength = np.divide(slope, 6 * size**2, out=np.zeros_like(size), where=size != 0)
    strength = strength.clip(0, 1)
    value = strength * (slope - strength * 3 * size**2)
    return scores, prior, shift, q, a, b, strength, value


class RelianceGainAudit(unittest.TestCase):
    def test_two_endpoints_and_intermediate_strengths(self):
        inputs = _uniform()
        strength = inputs[-2]
        self.assertTrue((strength == 0).any())
        self.assertTrue((strength == 1).any())
        self.assertTrue(((strength > 0) & (strength < 1)).any())
        error = audit.compare(*inputs)
        self.assertIsInstance(error, float)
        self.assertLess(error, 1e-13)

    def test_extreme_logits_and_unequal_report_probabilities(self):
        # Restrict the support to complementary 1100 and 0011 allocations.
        # At zero noise either report resolves every remaining target.
        prob = np.linspace(0.01, 0.99, 24)
        scores = np.full((24, 6), -10000.0)
        scores[:, 0] = np.log(prob)
        scores[:, -1] = np.log1p(-prob)
        scores += 1000
        prior = np.empty((24, 4, 3))
        drift = np.empty((256, 24, 4, 2, 3))
        for i in range(4):
            positive = np.delete([1, 1, 0, 0], i)
            x = np.where(positive, prob[:, None], 1 - prob[:, None])
            prior[:, i] = x
            for f in range(2):
                correct = positive if (i < 2) == (f == 0) else 1 - positive
                drift[:, :, i, f] = correct - x
        # Summed Bernoulli variance of the three remaining items.
        value = np.broadcast_to((3 * prob * (1 - prob))[:, None], (256, 24, 4))
        b = np.stack([value, value])
        error = audit.compare(
            scores,
            prior,
            drift,
            np.zeros((2, 256)),
            2 * b,
            b,
            np.ones_like(value),
            value,
        )
        self.assertLess(error, 1e-12)

    def test_kink_certificate_uses_both_slopes(self):
        # At 3/4 the quadratics agree and the slopes have opposite signs.
        a = np.broadcast_to(np.array([1.5, 0.45])[:, None, None, None], (2, 256, 24, 4))
        b = np.broadcast_to(np.array([1.5, 0.1])[:, None, None, None], a.shape)
        upper = audit._upper_bound(a, b, np.full(a.shape[1:], 0.75))
        np.testing.assert_allclose(upper, 0.28125, atol=1e-15, rtol=0)

    def test_reject_self_consistent_but_suboptimal_gain(self):
        inputs = _uniform()
        strength, value = inputs[-2:]
        strength[0, 0, 2] = 0
        value[0, 0, 2] = 0
        with self.assertRaisesRegex(ValueError, "optimality"):
            audit.compare(*inputs)

    def test_reject_ties_negative_guarantees_and_tampering(self):
        for index, loc, val in (
            (1, (1, 1, 0), 0.3),
            (2, (2, 1, 1, 0, 0), 0.2),
            (3, (0, 3), np.nan),
            (4, (1, 1, 1, 0), 1e-6),
            (5, (1, 1, 1, 0), 1e-6),
            (6, (0, 0, 0), 0.5),
            (6, (0, 0, 2), 1.01),
            (7, (1, 0, 0), -2e-12),
        ):
            inputs = _uniform()
            inputs[index][loc] = val
            with self.subTest(index=index), self.assertRaises(ValueError):
                audit.compare(*inputs)
