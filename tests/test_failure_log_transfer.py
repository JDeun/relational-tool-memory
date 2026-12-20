"""Synthetic checks of eight-item order decisions with per-batch reliability."""

import unittest

import numpy as np
import rtm_failure_log_selective as old
import rtm_failure_log_transfer as transfer
from test_failure_log_selective import TARGETS, _individual_risk


def _enumerate(prior, bits, reliability):
    """Sum both orientations and all 6,561 joint cause assignments per orientation."""
    causes = np.stack(np.unravel_index(np.arange(3**8), (3,) * 8), axis=1)
    same = TARGETS[causes, 0] == bits
    probability = prior[np.arange(8), causes].prod(axis=1)
    rows = []
    for match in (same, ~same):
        mass = probability * np.where(match, reliability, 1 - reliability).prod(axis=1)
        rows.append([np.bincount(item, weights=mass, minlength=3) for item in causes.T])
    joint = np.asarray(rows)
    evidence = joint[:, 0].sum(axis=1)
    weights = evidence / evidence.sum()
    conditional = joint / evidence[:, None, None]
    mixed = joint.sum(axis=0) / evidence.sum()
    skip = np.mean([_individual_risk(p) for p in mixed])
    check = 0.04 / 8 + sum(
        w * np.mean([_individual_risk(p) for p in states])
        for w, states in zip(weights, conditional, strict=True)
    )
    return {
        "posterior": weights[0],
        "yes": conditional[0],
        "no": conditional[1],
        "mixed": mixed,
        "pay": check < skip,
        "skipRisk": skip,
        "checkRisk": check,
    }


class FailureLogTransfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(97)
        self.prior = rng.dirichlet([1.2, 0.9, 1.5], size=(6, 8))
        self.bits = rng.integers(0, 2, size=(6, 8), dtype=np.uint8)

    def test_old_reliability(self):
        actual = transfer.policy(self.prior, self.bits, np.full(6, 0.75))
        expected = old.plan(self.prior, self.bits, 0.5)
        expected["yes"], expected["no"], _ = old.views(self.prior, self.bits)
        for key, value in expected.items():
            np.testing.assert_allclose(actual[key], value, atol=1e-12, rtol=0)
        self.assertEqual(actual["pay"].dtype, np.bool_)

    def test_full_joint_with_extreme_and_balanced_evidence(self):
        self.prior[:2] = [0.995, 0.002, 0.003]
        self.bits[0], self.bits[1] = 0, 1
        self.prior[2] = [0.5, 0.25, 0.25]
        r = np.array([0.995, 0.995, 0.75, 0.17, 0.61, 0.86])
        actual = transfer.policy(self.prior, self.bits, r)
        for i in range(len(r)):
            expected = _enumerate(self.prior[i], self.bits[i], r[i])
            for key, value in expected.items():
                with self.subTest(row=i, key=key):
                    np.testing.assert_allclose(
                        actual[key][i], value, atol=1e-12, rtol=0
                    )
        self.assertGreater(actual["posterior"][0], 1 - 1e-12)
        self.assertLess(actual["posterior"][1], 1e-12)
        self.assertTrue(actual["pay"][2])
        self.assertFalse(actual["pay"][:2].any())

    def test_rowwise_relabeling_preserves_every_decision(self):
        r = np.array([0.05, 0.22, 0.46, 0.55, 0.69, 0.93])
        flip = np.array([True, False, True, True, False, True])
        original = transfer.policy(self.prior, self.bits, r)
        revised = transfer.policy(
            self.prior, self.bits ^ flip[:, None], np.where(flip, 1 - r, r)
        )
        for key in ("posterior", "pay", "skipRisk", "checkRisk", "mixed", "yes", "no"):
            np.testing.assert_allclose(original[key], revised[key], atol=1e-12, rtol=0)

    def test_uninformative_log(self):
        result = transfer.policy(self.prior, self.bits, np.full(6, 0.5))
        for key in ("yes", "no", "mixed"):
            np.testing.assert_allclose(result[key], self.prior, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result["posterior"], 0.5, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            result["checkRisk"] - result["skipRisk"], 0.04 / 8, atol=1e-12, rtol=0
        )
        self.assertFalse(result["pay"].any())
