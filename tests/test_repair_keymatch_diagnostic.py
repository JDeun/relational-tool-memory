import unittest

import numpy as np
import rtm_repair_keymatch_diagnostic as d


class Attribution(unittest.TestCase):
    def test_only_wrong_cases_retrieved(self):
        pairs = np.arange(48).reshape(6, 2, 2, 2)
        first = np.arange(48) % 2 == 0
        index = np.broadcast_to(np.arange(4), (48, 4))
        wrong = (first[index] != first[:, None]) * 0.5
        weights = np.broadcast_to(wrong, (2, 48, 4))
        p = np.broadcast_to(first.astype(float), (2, 48))
        h = np.full((48, 2, 2, 16, 2, 2), 0.25)
        edge = np.broadcast_to((2 * first - 1)[:, None, None], (48, 2, 16))
        out = d.diagnose(weights, p, index, first, pairs, h, edge)
        np.testing.assert_array_equal(out["pastHit"], np.ones_like(p))
        np.testing.assert_array_equal(out["currentHit"], np.zeros_like(p))
        np.testing.assert_allclose(out["interval"], np.zeros((2, 2)))
        np.testing.assert_allclose(
            out["rate"], np.tile([0.4, 0.4, 0.8275, 0.8275], (2, 1))
        )

    def test_half_ties_and_language_balance(self):
        pairs = np.arange(48).reshape(6, 2, 2, 2)
        value = np.zeros((2, 48))
        value[:, pairs[:, 0]] = 1
        np.testing.assert_allclose(d.interval(value, pairs), np.full((2, 2), 0.5))
        np.testing.assert_allclose(
            d.hit(np.full(48, 0.5), value[0].astype(bool)), np.full(48, 0.5)
        )
