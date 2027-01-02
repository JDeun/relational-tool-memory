import unittest
from itertools import pairwise, product

import numpy as np
from crew_world import Record, reference, rollout


class WorldTest(unittest.TestCase):
    def test_detour(self):
        s = np.zeros(4, dtype=int)
        group = np.arange(4)
        u = np.full((4, 5), 0.9)
        r, y, z = rollout(s, group, u, 0.5, 0.75)
        self.assertEqual(r[:, 0].tolist(), [0, 1, 1, 1])
        self.assertEqual(r[:, 1].tolist(), [0, 1, 1, 0])
        self.assertEqual(y[:, 1].tolist(), [0, 1, 1, 0])
        self.assertEqual(z[:, 1, 1].tolist(), [0, 1, 0, 0])

    def test_collision_and_proposal(self):
        u = np.full((1, 5), 0.5)
        _, y, z = rollout(np.array([1]), np.array([0]), u, 0.7, 0.8)
        self.assertEqual(y.tolist(), [[1, 1, 0]])
        self.assertEqual(z[0, 0].tolist(), [1, 0])
        self.assertEqual(z[0, 2].tolist(), [1, 0])

    def test_reference_by_enumeration(self):
        for start, group in product(range(2), range(4)):
            cuts = [
                [0, 0.55, 1],
                [0, 0.08, 1],
                [0, 0.05, 0.12, 0.15, 1],
                [0, 0.84, 1],
                [0, 0.08, 1],
            ]
            cells = list(
                product(
                    *[[(v, (v + w) / 2, w - v) for v, w in pairwise(c)] for c in cuts]
                )
            )
            u = np.array(cells)[:, :, 1]
            weights = np.prod(np.array(cells)[:, :, 2], axis=1)
            r, y, z = rollout(
                np.full(len(u), start), np.full(len(u), group), u, 0.55, 0.84
            )
            pr, py, pz = reference(np.array([start]), np.array([group]), 0.55, 0.84)
            np.testing.assert_allclose(weights @ r, pr[0])
            for a, x in product(range(3), range(2)):
                w = weights * (r[:, a] == x)
                self.assertAlmostEqual(w @ y[:, a] / w.sum(), py[0, a, x])
                for i in range(2):
                    t = w * (y[:, a] == i)
                    np.testing.assert_allclose(t @ z[:, a] / t.sum(), pz[0, a, x, i])

    def test_journal(self):
        v = np.zeros((3, 12, 2), int)
        log = Record(v)
        edited = log.events()
        self.assertEqual(edited.sum(), 3)
        log.retract(1)
        np.testing.assert_array_equal(log.events(), v)
        log.restore(1)
        np.testing.assert_array_equal(log.events(), edited)
