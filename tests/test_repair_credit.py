"""Checks for reversal, credit isolation and asymmetric guardrails."""

import unittest

import numpy as np
import rtm_repair_credit_verify as verify


class CreditTest(unittest.TestCase):
    def test_counts_and_correction(self):
        _, b = verify.data.report()
        q = b["predictions"].copy()
        r = b["receipts"]
        before = verify.data.counts(q, r)
        q[3, 1] = q[3, 1, :, ::-1].copy()
        changed = verify.data.counts(q, r)
        self.assertEqual(changed[3, 1], 5)
        self.assertEqual((changed != before).sum(), 1)
        q[3, 1] = b["predictions"][3, 1]
        np.testing.assert_array_equal(before, verify.data.counts(q, r))

    def test_ambiguous_audit(self):
        _, b = verify.data.report()
        history = b["receipts"]
        history[0, 1, 2, :, 2] = history[0, 1, 2, :, 1]
        with self.assertRaises(ValueError):
            verify.data.counts(b["predictions"], history)

    def test_opposite_confidence(self):
        topics = np.arange(2)
        links = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        for c in (0, 1, 2, 3):
            a = verify.score.weights(topics, links, c)
            b = verify.score.weights(topics, links, 6 - c)
            np.testing.assert_allclose(a[:, [0, 2, 1, 3]], b)
            np.testing.assert_allclose(a.sum(-1), 0.25)

    def test_cannot_pass_on_pooled_gain_alone(self):
        family = np.repeat([3, 4, 5], 8)
        x = np.zeros((2, 2, 12, 24, 4, 4), np.int8)
        y = np.full(x.shape, 0.5)
        y[:, :, 0] = 0.65
        m = verify.detail.metrics(family, x, y)
        self.assertFalse(m["passed"].any())
        x[:, :, 0, :, 1:3, 2:] = 1
        m = verify.detail.metrics(family, x, y)
        self.assertTrue(m["distinct"].all())
        y[:, :, 6] = 0.65
        m = verify.detail.metrics(family, x, y)
        self.assertTrue(m["passed"].all())
        self.assertFalse(m["distinct"].any())
