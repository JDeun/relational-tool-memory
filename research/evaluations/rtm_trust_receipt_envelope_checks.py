"""Exhaustively check the relaxed R1487 bound on a tiny example."""

import unittest
from itertools import permutations, product

import numpy as np
import rtm_trust_receipt_envelope as e


class EnvelopeTests(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(1487)
        base = rng.random((4, 2))
        both = rng.random((4, 2, 2, 2))
        a = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        c = np.array([[0, 0], [1, 1], [1, 1], [0, 0]])

        def expand(m):
            row = {
                "actions": m.tolist(),
                "branches": e.digest(e.plan.paths(base, both, m).tolist()),
            }
            return e.expand(base, both, row)[1]

        def slow(m, i, j, state):
            t, side = m[i]
            return base[i, j] if j < t else both[i, j, side, (state >> side) & 1]

        y = np.array(list(product((0, 1), repeat=8))).reshape(-1, 4, 2)
        scores = []
        for assignment in permutations(range(4)):
            p, q = [
                np.array(
                    [
                        [slow(m, i, j, z) for j in range(2)]
                        for i, z in enumerate(assignment)
                    ]
                )
                for m in (a, c)
            ]
            scores.append(((q - y) ** 2 - (p - y) ** 2).mean((1, 2)).max())
        self.assertAlmostEqual(max(scores), e.envelope(expand(a), expand(c))[0])

    def test_balance(self):
        p = np.zeros((4, 3, 4))
        q = p.copy()
        q[:, :, 0] = 1
        self.assertEqual(e.envelope(p, q)[0], 0.25)
        self.assertEqual(e.envelope(p, p)[0], 0)
