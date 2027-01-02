"""FIN checks on a deterministic rational grid and two hand-built tokens."""

import json
import math
import unittest
from itertools import product

import numpy as np
import rtm_repair_memodaydory_fin as fin


def _toy():
    x, y, z = [1.0, 0.0], [0.0, 1.0], [0.6, -0.8]
    return tuple(
        np.array(a)
        for a in (
            x,
            [[x, z, y], [z, y, x]],
            [
                [[0.3, 0.1, 0.5], [0.4, -0.6, 0.2], [0.2, -0.9, -0.1]],
                [[-0.2, 0.5, 0.3], [0.5, 0.1, -0.7], [0.4, 0.8, 0.2]],
            ],
            [y, z],
            [[0.6, 0.8, 0.0], [0.0, 1.0, 0.0]],
        )
    )


class Fin(unittest.TestCase):
    def test_grid(self):
        # w=e0. Check every feasible u on a quarter-integer 2D grid.
        grid = [i / 4 for i in range(-4, 5)]
        for a, b in product((-1.0, 0.0, 0.75), (0.0, 0.5, 1.0)):
            s = math.hypot(a, b)
            for e, z, kc, rad in (
                (1.0, 1.0, 0.0, 1.0),
                (1.0, 0.75, 0.5, 0.25),
                (0.5, 0.5, -0.25, 0.25),
                (0.5, 0.5, 0.5, 0.0),
                (0.0, 0.0, 0.0, 0.0),
            ):
                near, far = fin.distances(s, a, e, z, kc, rad)
                self.assertGreaterEqual(near + 1e-12, max(0.0, s - e))
                self.assertLessEqual(far, s + e + 1e-12)
                for p, h in product(grid, repeat=2):
                    if math.hypot(p, h) <= e and abs(p) <= z and abs(p - kc) <= rad:
                        d = math.hypot(a - p, b - h)
                        self.assertTrue(near - 1e-12 <= d <= far + 1e-12)

    def test_slab_extrema(self):
        # Orthogonal slice u0=.6, |u1|<=.8. Endpoints are attainable.
        near, far = fin.distances(1.0, 0.0, 1.0, 1.0, 0.6, 0.0)
        self.assertAlmostEqual(near, math.hypot(0.6, 0.2))
        self.assertAlmostEqual(far, math.hypot(0.6, 1.8))
        with self.assertRaises(ArithmeticError):
            fin.distances(1.0, 0.0, 1.0, 0.25, 0.75, 0.1)
        with self.assertRaises(ValueError):
            fin.distances(math.inf, 0.0, 1.0, 1.0, 0.0, 1.0)

    def test_two_endpoints(self):
        rows = [fin.single(_toy(), t) for t in (1, 2)]
        report = fin.aggregate(rows)
        json.dumps(report, allow_nan=False)
        for key in ("effect", "total"):
            self.assertEqual(
                report[key]["array"]["certified"], report[key]["fin"]["certified"]
            )
        self.assertLessEqual(report["maxPathDiscrepancy"], fin.TOL)

    def test_tie_requires_replay(self):
        u, k, v, q, w = _toy()
        k[:] = [0.0, 1.0]
        v.fill(0)
        q[:] = [0.0, 1.0]
        report = fin.aggregate([fin.single((u, k, v, q, w), 2)])
        costs = report["effect"]["fin"]
        self.assertEqual(costs["hybridColumns"], 6 + 18)
        self.assertEqual(costs["hybridColumnsWithRestore"], 6 + 36)
        self.assertEqual(report["auditReplay"]["tokensIncludingRestoration"], 4)
        self.assertEqual(report["auditReplay"]["maxRestoredStateError"], 0)

    def test_reuse_and_restore_nonzero(self):
        u, k, v, q, w = _toy()
        buf = np.zeros((2, 3))
        orig = buf
        fin.replay(buf, k, v, 2, None)
        before = buf.copy()
        fin.replay(buf, k, v, 2, u)
        self.assertGreater(np.linalg.norm(buf - before), 0.0)
        fin.replay(buf, k, v, 2, None)
        self.assertIs(orig, buf)
        np.testing.assert_array_equal(buf, before)
        np.testing.assert_allclose(q[-1] @ buf @ w[-1], q[-1] @ before @ w[-1])

    def test_nonfinite(self):
        case = _toy()
        case[2][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            fin.single(case, 1)
