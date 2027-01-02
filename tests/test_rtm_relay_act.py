import unittest

import numpy as np
from rtm_relay_act import beliefs, normalize, rollout
from rtm_relay_bayes import plan
from rtm_relay_protocol import Evidence


class Policy(unittest.TestCase):
    def test_skip(self):
        w = np.ones((1, 1))
        p = np.zeros((1, 1, 6, 4))
        p[..., 2] = 1
        pair = plan(w, p)
        answer = rollout(pair, True, lambda i, a: self.fail())
        self.assertEqual(answer.tolist(), [[-1, -1, 10, 10]])

    def test_single(self):
        w = np.ones((1, 1))
        p = np.zeros((1, 1, 6, 4))
        p[..., 0] = 1
        p[:, :, 2, :] = 0.25
        pair = plan(w, p)
        probes = []

        def observe(i, a):
            probes.append((i, a))
            return 3

        self.assertEqual(rollout(pair, False, observe, pair).tolist(), [[2, 3, 0, 15]])
        self.assertEqual(probes, [(0, 2)])

    def test_vote(self):
        e = Evidence(
            np.zeros((1, 2), int), np.zeros((1, 6, 3), int), np.zeros((1, 2, 3), int)
        )
        w, p, _ = beliefs({}, e, "vote")
        np.testing.assert_allclose(p, normalize(p))
        self.assertEqual(w[0, 0], 1.0)

    def test_actual_response(self):
        rng = np.random.default_rng(11)
        w = normalize(rng.random((12, 9)))
        p = normalize(rng.random((12, 9, 6, 4)))
        checks = []

        def call(i, a):
            return (i + a) % 4

        for optional in (False, True):
            dist = plan(w, p)
            external = rollout(dist, optional, call)
            internal = rollout(dist, optional, call, None, (w, p), checks)
            np.testing.assert_array_equal(external, internal)
        self.assertEqual(len(checks), 2)
