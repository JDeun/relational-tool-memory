"""R928. Verify prefix invariance, withdrawal and binary Brier limits."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_recheck_subset_score as score

subset = score.subset


class WithdrawalTests(unittest.TestCase):
    def test_bounds(self):
        z = np.random.default_rng(92801)
        a, b, both = z.random((3, 100))
        clipped, lo, hi = score.endpoints(a, b, both)
        np.testing.assert_array_equal(clipped, np.median([a, b, both], axis=0))
        for y in (0, 1):
            ideal = hi if y else lo
            for sub in (clipped, *(a * t + b * (1 - t) for t in np.linspace(0, 1, 17))):
                self.assertTrue(((ideal - y) ** 2 <= (sub - y) ** 2 + 1e-14).all())
        np.testing.assert_array_equal(score.endpoints(a, b, a)[0], a)

    def test_replay_visibility(self):
        def advance(state, row, reply):
            state.append(reply)
            return sum(1 for v in state if v is not None) / 2

        with patch.object(subset.history, "advance", advance):
            initial = []
            expected = np.stack([np.zeros(64), np.repeat([0.0, 0.5, 1.0], [3, 7, 54])])
            out = subset.group(initial, range(64), {10: 0, 3: 1}, expected)
            self.assertEqual(initial, [])
            self.assertEqual(out["maxDrift"], 0)
            self.assertEqual(out["steps"], [3, 10])
            self.assertEqual(out["paths"][2][:11], [0] * 10 + [0.5])
            self.assertEqual(out["paths"][1], [0] * 3 + [0.5] * 61)
