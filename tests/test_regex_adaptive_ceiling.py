"""Sequential urn validation on every ordered prefix in the new comparison."""

import unittest

import numpy as np
import rtm_regex_adaptive_ceiling as m
from test_regex_alert_ceiling import DEVELOPMENT, _joint, _risks


class AdaptiveCeiling(unittest.TestCase):
    def test_ordered_posterior_and_bayes_risks(self):
        adaptive = tuple(
            (w / 3, a, k)
            for a in (0.25, 1.0, 3.0)
            for k, w in ((0, 0.5), (2, 0.125), (5, 0.125), (7, 0.125), (10, 0.125))
        )
        shift = tuple(
            (w, a, k)
            for a in (0.18, 1.7)
            for k, w in ((0, 0.25), (3, 0.125), (9, 0.125))
        )
        accumulated = np.zeros((3, 4))
        for start in range(0, 3**12, 3**9):
            idx = np.arange(start, start + 3**9)
            h = (idx[:, None] // (3 ** np.arange(12))) % 3
            test = _joint(h, shift)
            best = _risks(test, test)
            for i, mix in enumerate((DEVELOPMENT, adaptive, shift)):
                source = _joint(h, mix) if i != 2 else test
                p = source / source.sum(-1, keepdims=True)
                expected = _risks(p, p)
                chosen = (expected <= expected.min(-1, keepdims=True) + 1e-14).argmax(
                    -1
                )
                row = np.arange(len(h))
                costs = _risks(test, p)
                accumulated[i] += np.array(
                    [
                        costs[row, chosen].sum(),
                        costs.min(-1).sum(),
                        best[row, chosen].sum(),
                        best.min(-1).sum(),
                    ]
                )
        with np.load(m.DEST.with_suffix(".npz")) as v:
            np.testing.assert_allclose(
                accumulated, v["result"][:, 4:8], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                v["totals"].sum(0), v["result"], atol=1e-12, rtol=0
            )

    def test_unseen_or_malformed(self):
        with self.assertRaises(ValueError):
            m.infer(np.zeros((4, 13), int))
        with self.assertRaises(ValueError):
            m.infer(np.full((2, 12), 3))
