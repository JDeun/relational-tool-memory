import unittest

import numpy as np
import rtm_repair_stopaudit_verify as v


class Verify(unittest.TestCase):
    def test_counts(self):
        rng = np.random.default_rng(7197)
        a = (17, 4, 2, 2, 2, 3, 16)
        args = (
            rng.integers(3, size=a),
            rng.integers(4, size=a),
            rng.integers(-1, 2, (2, 4, 68, 128)),
            np.full((5, 5, 17), 1 / 17),
            np.repeat(list(np.ndindex(8, 2, 2)), 4, axis=0),
        )
        prior = {"mean": rng.random((5, 5, 2, 7, 68)), "wrong": rng.random((5, 5, 7))}
        passed = np.array([True, False])
        result = v.score.integrate(*args)
        result.update(v.score.compare(result, prior, passed))
        expected = v.confirm(v.totals(*args), prior, passed)
        v.compare(result, expected)
        result["usage"][0, 0, 0, 0] += 0.01
        with self.assertRaises(ValueError):
            v.compare(result, expected)
