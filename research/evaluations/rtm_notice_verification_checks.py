"""Single-check budget, tie handling and prefix invariance."""

import unittest

import numpy as np
import rtm_notice_verification as trial


class SourceChecks(unittest.TestCase):
    def test_ties(self):
        values = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [2, 1, 1, 0]])
        np.testing.assert_array_equal(trial.choose(values), [[0.5, 0.5, 0, 0], [0.25] * 4, [1, 0, 0, 0]])

    def test_no_lookahead(self):
        rng = np.random.default_rng(80901)
        a, c, p = rng.random((3, 16, 8, 4, 8))
        full = trial.allocation(a, c, p)
        for v in (a, c, p):
            v[..., 1:] = np.nan
        partial = trial.allocation(a, c, p)
        for k, v in full.items():
            np.testing.assert_array_equal(v, partial[k])
            if k not in ("none", "all"):
                np.testing.assert_allclose(v.sum(-1), 1, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
