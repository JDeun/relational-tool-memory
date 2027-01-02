import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_dovekie_grade as g
import rtm_repair_memodaydory_tandem_grade as t


def toy_layout(targets, probes, policy):
    """Two toy situations, two languages, two modes, all first signals zero."""
    situations = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}
    pairs = {(s, m): [4 * s + m, 4 * s + 2 + m] for s in range(2) for m in range(2)}
    roles = {i: {0: 2 * i, 1: 2 * i + 1} for i in range(4)}
    groups = {name: {"all": list(range(8))} for name in t.GROUPS}
    groups["tool"] = situations
    groups["change"] = {"flip": situations[0], "hold": situations[1]}
    cases = [
        t.Case(i, m, int(i < 2 and m), 0, *t._read(policy[i][m], (0, 1)))
        for i in range(4)
        for m in (0, 1)
    ]
    return t.Layout(cases, situations, pairs, roles, groups)


def toy_predictions():
    def arm(table):
        return {
            "bits": [[0, 0] for _ in range(4)],
            "policy": [[table, table] for _ in range(4)],
        }

    rows = {k: arm([0] * 13) for k in g.ARMS}
    # Invert only on the route's own policy. Precommitted common bits agree.
    rows["l0"] = arm([1, 0, 0] + [0] * 6 + [1] * 4)
    # Ask twice and return the original verdict.
    rows["joint"] = arm([1, 1, 1] + [0] * 10)
    return rows


class DovekieGradeTest(unittest.TestCase):
    def evaluate(self, rows):
        with patch.object(t, "ROWS", 4), patch.object(t, "_layout", toy_layout):
            return g.grade({}, {}, rows)

    def test_own_and_common(self):
        result = self.evaluate(toy_predictions())
        self.assertEqual(result["arms"]["l0"]["cost"]["requests"]["after"], 8)
        self.assertEqual(result["commonArms"]["l0"]["cost"]["requests"]["after"], 0)
        self.assertEqual(result["vs"]["l0"]["after"]["net"], 8)
        self.assertEqual(result["commonVs"]["l0"]["after"]["net"], 0)
        flags = g.flags(result)
        self.assertEqual(len(flags), g.FLAG_COUNT)
        self.assertTrue(all(type(v) is bool for v in flags.values()))
        self.assertTrue(flags["afterBetter_l0"])
        self.assertFalse(flags["commonAfterBetter_l0"])
        self.assertTrue(flags["policyPairUtilityBetter_joint"])
        self.assertFalse(flags["policyPairsBetter_joint"])
        self.assertFalse(flags["firstUtilityAtLeast_pre"])
        self.assertTrue(flags["probeUtilityAtLeast_pre"])
        self.assertFalse(flags["mainPass"])

    def test_gates_and_schema(self):
        result = self.evaluate(toy_predictions())
        start = g.flags(result)
        result["arms"]["internal"]["flipPairs"] = 1
        for name in g.ARCHITECTURES:
            for k in ("after", "pairs", "flipPairs", "holdPairs"):
                result["arms"][name][k] = result["arms"]["internal"][k] - 1
            result["vs"][name]["after"].update(leaveMin=1, leaveToolMin=1)
        self.assertTrue(g.flags(result)["mainPass"])
        result["arms"]["internal"]["utility64"]["requests"]["after"] -= 1
        self.assertFalse(g.flags(result)["mainPass"])
        self.assertEqual(start.keys(), g.flags(result).keys())

    def test_policy_controls_keep_bits(self):
        rows = toy_predictions()
        rows["joint"]["bits"][0][0] = 1
        with self.assertRaisesRegex(ValueError, "bits"):
            self.evaluate(rows)

    def test_unrequested_signal(self):
        rows = toy_predictions()
        rows["l0Soft"]["policy"][1][1][9] = 1
        with self.assertRaisesRegex(ValueError, "Unobserved"):
            self.evaluate(rows)
