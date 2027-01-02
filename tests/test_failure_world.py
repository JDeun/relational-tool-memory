"""Fictional micro-cases only, independent of the held-out worlds."""

import unittest

import numpy as np
from failure_trial import act
from failure_world import Ledger, Public, channel, execute, response


class FailureWorldTest(unittest.TestCase):
    def test_confounded_original(self):
        c = np.arange(3)
        np.testing.assert_array_equal(execute(c, 0, False), [0, 0, 0])
        np.testing.assert_array_equal(execute(c, 1, False), [1, 0, 0])
        np.testing.assert_array_equal(execute(c, 0, True), [0, 1, 0])
        np.testing.assert_array_equal(
            response(c, np.ones((3, 2), int)), [[0, 1], [1, 0], [1, 1]]
        )

    def test_coupled_errors(self):
        for coupled in (True, False):
            a = channel(coupled)
            np.testing.assert_allclose(a.sum((1, 2)), 1)
            self.assertAlmostEqual(a[2, 1, 1], 0.2 if coupled else 0.08**2)

    def test_ledger(self):
        past = np.zeros((2, 24, 7), int)
        past[0, 22, 0] = 1
        public = Public(
            past, np.array([[1, 0, 0, 0], [0, 0, 0, 0]]), np.ones(2), np.ones((2, 2))
        )
        log = Ledger(public)
        np.testing.assert_array_equal(log.position, [22, 23])
        changed = log.materialize()
        self.assertEqual(np.count_nonzero(changed != past), 2)
        log.revoke(1)
        np.testing.assert_array_equal(log.materialize(), past)
        log.apply_again(1)
        np.testing.assert_array_equal(log.materialize(), changed)

    def test_paid_only(self):
        pub = Public(None, None, np.array([2, 2]), np.array([[3.0, 3.0], [0.01, 0.1]]))
        joint = np.zeros((2, 3, 2, 2))
        joint[:, 0, 1, 0] = 0.5
        joint[:, 1, 0, 1] = 0.5
        requests = []

        def mock(i, k):
            requests.append((i.tolist(), k.tolist()))
            return np.zeros_like(k)

        self.assertEqual(act(joint, pub, mock)["trace"], [[0, -1, -1], [3, 1, -1]])
        self.assertEqual(requests, [([1], [3])])
