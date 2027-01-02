"""Enumerate small games and check causal receipt replacement and state boundaries."""

import unittest
from itertools import product

import numpy as np
import rtm_trust_receipt_states as s


class StateTests(unittest.TestCase):
    def test_sequence(self):
        x = np.array([[0, 1, 0, -1, 0, 1, -1]]) * np.log(2.0)
        np.testing.assert_array_equal(s.classify(x, False), [[0, 2, 0, 1, 0, 2, 1]])
        np.testing.assert_array_equal(s.classify(x, True), [[0, 2, 0, 1, 3, 4, 1]])
        pos = np.exp(x) / (1 + np.exp(x))
        mass = np.stack([1 - pos, pos, 1 - pos, pos], -1) / 2
        a = np.array([[0, 0]])
        g = s.states(mass, a, True)

        def get(bit):
            return s.select(g, np.array([bit]))

        orig = get(1)
        np.testing.assert_array_equal(get(-1), np.full_like(orig, -1))
        np.testing.assert_array_equal(
            get(0), s.states(mass[:, :, [1, 0, 3, 2]], a, True)[:, 1]
        )
        np.testing.assert_array_equal(get(1), orig)
        mass[:, 4:] = 0.25
        np.testing.assert_array_equal(s.states(mass, a, True)[:, :, :4], g[:, :, :4])
        a[:, 0] = 4
        np.testing.assert_array_equal(s.states(mass, a, True), np.zeros_like(g))

    def test_allocations(self):
        rng = np.random.default_rng(1523)
        p = rng.random((2, 3, 4))
        y = rng.integers(2, size=p.shape)
        v = rng.random((2, 3, 2, 4, 2))
        groups = rng.integers(3, size=v.shape[:-1])
        games = s.games(p, y, v, groups, 3)
        answer = s.solve(p, y, v, groups, 3, steps=32)
        best = -1
        for coeff in product(np.linspace(0, 1, 5), repeat=3):
            w = np.column_stack((coeff, 1 - np.asarray(coeff)))
            pred = (v * w[groups]).sum(-1)
            direct = []
            for flip in range(-1, 3):
                z = np.where(
                    np.arange(3)[None, :, None] == flip, pred[:, :, 1], pred[:, :, 0]
                )
                direct.append(((y - p) ** 2 - (y - z) ** 2).mean((1, 2)))
            gains = np.stack(direct, axis=1)
            calc = sum((m @ z) @ z for m, z in zip(games, w, strict=True))
            np.testing.assert_allclose(gains, calc, rtol=0, atol=1e-13)
            best = max(best, gains.min(1).mean())
        self.assertLessEqual(best, answer["upper"]["gain"] + 1e-12)
        static = s.base.solve(p, y, v, steps=32)
        single = s.solve(p, y, v, np.zeros_like(groups), 1, steps=32)
        for k in ("upper", "lower"):
            self.assertAlmostEqual(single[k]["gain"], static[k]["gain"])
