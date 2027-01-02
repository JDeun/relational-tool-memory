"""Hand-built cooperation worlds, including consequences of switching stations."""

import copy
import math
import unittest

import numpy as np
from crew_score import cross, score


def _agent(action, partner):
    r = np.full((4, 3), 0.25)
    y = np.full((4, 3, 2), 0.6 if partner else 0.4)
    y[:, action, :] = partner
    z = np.zeros((4, 3, 2, 2, 2))
    f = 1 - partner
    return {
        "r": r.tolist(),
        "y": y.tolist(),
        "z": z.tolist(),
        "trace": [[action, k % 2, f, 1, 1, f] for k in range(4)],
    }


def _sample():
    left = _agent(1, 1)
    right = _agent(2, 0)
    # Partner starts at station one, then responds to F by taking that station.
    return {
        "group": [0, 1, 2, 3],
        "costs": [[0, 0.125, 0.25]] * 4,
        "reply": [[k % 2] * 3 for k in range(4)],
        "first": [[1] * 3] * 4,
        "second": [[[0, 1]] * 3] * 4,
        "oracle": {
            "r": [[0.25] * 3] * 4,
            "y": np.ones((4, 3, 2)).tolist(),
            "z": np.broadcast_to([0, 1], (4, 3, 2, 2, 2)).tolist(),
        },
        "methods": {"left": left, "right": right},
    }


class CrewScoreTest(unittest.TestCase):
    def test_totals_and_diagonal(self):
        p = _sample()
        metrics = score(p)
        for key in ("left", "right"):
            self.assertEqual(metrics[key], cross(p, key, key))
            self.assertEqual(metrics[key], cross(p, key, key, after_first=True))
        t = metrics["left"]["all"]
        self.assertEqual((t["first"], t["second"], t["both"]), (4, 4, 4))
        self.assertEqual((t["check"], t["handoff"], t["watch"]), (4, 0, 0))
        self.assertEqual((t["net"], t["expected"], t["cost"]), (11.5, 11.5, 0.5))
        self.assertAlmostEqual(t["nll_r"], -math.log(0.25 * 0.75) / 2)
        self.assertEqual((t["nll_y"], t["nll_z"]), (0, 0))
        self.assertEqual(metrics["left"]["group2"]["both"], 1)
        self.assertEqual(metrics["left"]["omit2"]["both"], 3)
        q = metrics["right"]["all"]
        self.assertEqual((q["first"], q["second"], q["handoff"]), (0, 0, 4))
        self.assertEqual((q["net"], q["expected"]), (-1, -1))
        self.assertAlmostEqual(q["nll_z"], -math.log(1e-15))

    def test_switch_first_changes_partner(self):
        p = _sample()
        t = cross(p, "left", "right")["all"]
        self.assertEqual((t["check"], t["first"], t["second"]), (4, 0, 0))
        self.assertEqual((t["net"], t["expected"]), (-0.5, -0.5))
        self.assertAlmostEqual(t["nll_y"], -math.log(0.4))
        last = cross(p, "left", "right", after_first=True)["all"]
        self.assertEqual((last["check"], last["first"], last["second"]), (4, 4, 4))
        self.assertEqual((last["net"], last["expected"]), (11.5, 11.5))

    def test_undo_restores_action_but_not_always_probabilities(self):
        p = _sample()
        a, b = p["methods"].values()
        a["undo"] = copy.deepcopy(a)
        a["edit"] = copy.deepcopy(b)
        a["redo"] = copy.deepcopy(b)
        # Unused action's reply forecast only, leaving all choices unchanged.
        a["undo"]["r"][1][0] = 0.1
        t = score(p)["left"]["all"]
        self.assertEqual(
            (t["edited_lost"], t["edited_gained"], t["recovered"]), (4, 0, 4)
        )
        self.assertEqual((t["edited_trace"], t["edited_action"]), (4, 4))
        self.assertEqual((t["undo_equal"], t["redo_equal"]), (3, 4))

    def test_bad_records(self):
        for col in range(6):
            p = _sample()
            p["methods"]["left"]["trace"][0][col] ^= 1
            with self.assertRaises(ValueError):
                score(p)
        p = _sample()
        p["second"][0][0][0] = 2
        with self.assertRaises(ValueError):
            score(p)
