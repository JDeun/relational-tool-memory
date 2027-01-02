import unittest

import numpy as np
from rtm_repair_memolinkprobe_policy import env, respond, transfer


class Check(unittest.TestCase):
    def test_three_rules(self):
        bits = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        for i, targets in enumerate(([2, 1, 3, 0], [1, 2, 3, 0], [0, 0, 0, 0])):
            np.testing.assert_array_equal(transfer(bits, np.full(4, i)), targets)
        self.assertEqual(env(1)[2].shape, (8192, 2))

    def test_reveal(self):
        prob = np.ones((1, 4)) / 4
        hidden = np.array([[0, 1, 0, 0]])

        def bad(p, query):
            choice = np.zeros((1, 8), int)
            query(0, choice)
            query(1, choice)

        with self.assertRaises(ValueError):
            respond(prob, hidden, bad)
        with self.assertRaises(ValueError):
            respond(prob, hidden, lambda p, q: q(1, np.zeros((1, 8), int)))
