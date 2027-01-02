import json
import unittest
from fractions import Fraction as Q

import rtm_repair_memodaydory_flyingfish as m


class ObjectiveChecks(unittest.TestCase):
    def test_summary_disjoint(self):
        scores = {
            "mse": (Q(-2), Q(-1), Q(-1), Q(-2)),
            "individual": (1.0, 1.1, 1.0, 1.1),
            "joint": (0.4, 0.3, 0.4, 0.3),
        }
        stats = m.Summary()
        stats.add(
            ((3, 4, 1), (1, 0, 7)),
            Q(2),
            Q(),
            scores,
            {key: m.ranking(v) for key, v in scores.items()},
        )
        out = stats.export()
        self.assertEqual(out["disjoint"]["individual_vs_joint"], 1)
        self.assertEqual(out["disjoint"]["mse_vs_joint"], 0)
        self.assertEqual(out["no_common_to_three"], 1)
        self.assertEqual(out["max_loss"]["mse_using_joint"]["best_tie"]["loss"], 0)
        json.dumps(out, sort_keys=True, allow_nan=False)

    def test_primitive(self):
        self.assertEqual(m.direction((0, -2, 2)), (0, 1, -1))
        self.assertEqual(m.direction((1, 2, -1)), (1, 2, -1))
        with self.assertRaises(ValueError):
            m.direction((0, 0, 0))

    def test_unit_projection(self):
        self.assertEqual(m.mse((3, 4, 0), (2, 0, 0), Q(2)), Q(22, 25))
        self.assertEqual(m.mse((3, 4, 0), None, Q(2)), 1)

    def test_orthogonal_pair(self):
        rows = m.values(((1, 0, 0), (0, 0, 1)), Q(3))
        self.assertEqual(rows[1].mse, Q(7, 4))
        self.assertAlmostEqual(rows[1].individual, 7 / 6)
        self.assertAlmostEqual(rows[1].joint, 1 / 3)
        self.assertEqual(rows[0], rows[2])

    def test_once_only_fee(self):
        rows = [m.Values(Q(2), 1, 0.25), m.Values(Q(3, 2), 1.25, 0.375)]
        costs = m.utilities(rows, Q(1, 8))
        self.assertEqual(costs["mse"], (-2, Q(-13, 8)))
        self.assertEqual(costs["joint"], (0.25, 0.25))
        self.assertEqual(costs["individual"], (1, 1.125))

    def test_tie_overlap(self):
        self.assertEqual(
            m.ranking([0, 0.5, 1, 0.5 + m.k.TOL / 2]), ((2,), (1, 3), (0,))
        )
        self.assertEqual(m.regrets((0, 0.5, 1, 0.5), (1, 2)), (0.5, 0.0))
