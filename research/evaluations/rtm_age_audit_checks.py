"""R1076. Check budget ties, causal timing and randomization."""

import unittest

import numpy as np
import rtm_age_audit as audit
import rtm_age_audit_score as score


class AuditTests(unittest.TestCase):
    def test_four_ways(self):
        a = audit.choose(
            np.array([0.5, 0.6, 0.25, 0.8, 0.75]),
            np.array([0.12, 0.35, 0.30, 0.03, 0.02]),
            np.array([False, True, True, False]),
        )
        np.testing.assert_array_equal(a["posterior"], [1, 0, 0, 0])
        np.testing.assert_array_equal(a["disagreement"], [0, 0.5, 0.5, 0])
        np.testing.assert_array_equal(a["impact"], [0, 0, 1, 0])
        np.testing.assert_array_equal(a["product"], [0, 1, 0, 0])
        np.testing.assert_array_equal(
            audit.ties(np.array([0.7, 0.7 - 1e-13, 0.0, 0.0])), [0.5, 0.5, 0.0, 0.0]
        )

    def test_no_retroactive_credit(self):
        loss = np.ones((2, 4, 7))
        clean = np.zeros((2, 7))
        eligible = np.arange(7)[None] >= np.array([2, 5])[:, None]
        hit = np.full((2, 4), 0.25)
        result = score.mix_loss(loss, clean, hit, eligible)
        np.testing.assert_array_equal(result[~eligible], 1.0)
        np.testing.assert_array_equal(result[eligible], 0.75)

    def test_prefix(self):
        rng = np.random.default_rng(107601)
        rows = []
        for i in range(12):
            base = rng.dirichlet(np.ones(16), size=4)
            point = 1 + i % 3
            witness = i % 2
            obs = base * (((np.arange(16) >> point) & 1) == witness)
            rows.append((obs, base, point, witness))
        h = audit.full.source.age.schedule([1, 2, 3], [1, 2, 3], 3, 12)[3:]
        ledger = {0: 1, 2: 1, 4: 0, 5: 1, 6: 1, 7: 1, 9: 0, 11: 1}
        args = (rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4)), rows, ledger, h)
        original, choices = audit.decide(args)
        ledger[6] ^= 1
        altered, result = audit.decide(args)
        np.testing.assert_array_equal(original[:6], altered[:6])
        for k in choices:
            np.testing.assert_array_equal(result[k], choices[k])
