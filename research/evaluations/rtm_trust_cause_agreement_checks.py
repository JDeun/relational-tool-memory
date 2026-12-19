"""State agreement and the oracle for two possible replies."""

import unittest

import numpy as np
import rtm_trust_cause_agreement_score as score


class Agreement(unittest.TestCase):
    def test_ties(self):
        z = np.zeros((6, 4, 2))
        z[:4, :, 0] = np.eye(4)
        z[4, 1:3, 1] = 0.5
        z[5, :, 1] = 0.25
        decision = score.trial.mode(z)
        np.testing.assert_array_equal(decision, [0, 1, 2, 0, 0, 0])
        d = score.trial.rules(decision, np.array([1, 1, 2, 1, 1, 0]))
        np.testing.assert_array_equal(d[0], [0, 1, 2, 0, 0, 0])
        np.testing.assert_array_equal(d[1], [0, 2, 1, 0, 0, 0])

    def test_oracle(self):
        a = np.full((1, 2, 256), 0.5)
        y = np.array([[0, 1]])
        p = np.array(
            [
                [[[0.0, 1.0]], [[1.0, 0.0]]],
                [[[1.0, 0.0]], [[0.0, 1.0]]],
                np.full((2, 1, 2), 0.5),
            ]
        )
        one, two = score.ceilings(p, y, a, score.fit.moments(a))
        np.testing.assert_allclose(one, 0.25, atol=1e-12)
        np.testing.assert_allclose(two, 0, atol=1e-12)

    def test_dispatch(self):
        a = np.full((2, 1, 4), 0.5)
        p = np.zeros((3, 2, 1, 4))
        q = 1 - p
        left = np.array([[[0, 1, 2, 1]], [[1, 2, 0, 2]]])
        right = left.copy()
        right[:, :, 3] = 0
        v = score.trial.apply(a, p, q, score.trial.rules(left, right))
        np.testing.assert_array_equal(v[0, 0, 0, 0], [0.5, 0, 1, 0.5])
        np.testing.assert_array_equal(v[1, 0, 0, 0], [0.5, 1, 0, 0.5])
        np.testing.assert_array_equal(v[-1], 0.5)
