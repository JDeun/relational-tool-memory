import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_pochard_grade as g


def toy():
    cases = []
    for i in range(4):
        meta = (i // 2, 0, 1, 0, i % 2, 0, 0, 0)
        for m in range(2):
            cases.append(
                g.Case(
                    i,
                    m,
                    meta,
                    m,
                    1,
                    (1, 0, 1),
                    (0, 1, 0, 1),
                    ("weakNegative", "strongPositive")[m],
                )
            )

    def arm(name):
        action = g.ALLOWED.get(name, (1,))[0]
        return {
            "base": [[0, 0] for _ in range(4)],
            "early": [[[0, 0] for _ in range(2)] for _ in range(4)],
            "action": [[[action, action] for _ in range(2)] for _ in range(4)],
            "bits": [
                [[[0, int(action != 0)] for _ in range(2)] for _ in range(2)]
                for _ in range(4)
            ],
            "route": [[[[0, 0] for _ in range(2)] for _ in range(2)] for _ in range(4)],
        }

    predictions = {name: arm(name) for name in g.ARMS}
    predictions["internal"].update(
        clear=[[1, 0] for _ in range(4)], sensitive=[[1, 1] for _ in range(4)]
    )
    return cases, predictions


class PochardTest(unittest.TestCase):
    def test_interventions(self):
        self.assertEqual(g._answers(1, 0, 1, 1, 0), (1, (0, 1, 0)))
        self.assertEqual(g._answers(1, 0, 2, 1, 1), (1, (1, 1, 1)))
        self.assertEqual(g._answers(1, 1, 0, 0, 1), (0, (0, 1, 0)))

    def test_chosen_only(self):
        cases, rows = toy()
        self.assertEqual(g._read(cases[0], rows["alwaysCmd"])[2], 0)
        self.assertEqual(g._read(cases[0], rows["internal"])[2], 1)
        rows["stop"]["bits"][0][0][0][1] = 1
        with (
            patch.object(g, "ROWS", 4),
            self.assertRaisesRegex(ValueError, "Unrequested"),
        ):
            g._validate_predictions(rows)

    def test_gates(self):
        cases, rows = toy()
        with (
            patch.object(g, "ROWS", 4),
            patch.object(g, "_observations", return_value=cases),
        ):
            base = g.grade({}, {}, rows)
            for k in g.ARCHITECTURES:
                rows[k]["bits"] = rows["stop"]["bits"]
            changed = g.grade({}, {}, rows)
        first = g.flags(base)
        self.assertFalse(first["mainPass"])
        self.assertTrue(first["foldAllEqual"])
        self.assertTrue(first["policyUtilityBetter_stop"])
        self.assertFalse(first["policyFewerCalls_alwaysBest"])
        final = g.flags(changed)
        self.assertEqual(first.keys(), final.keys())
        self.assertEqual(len(first), g.FLAG_COUNT)
        self.assertTrue(final["mainPass"])
        self.assertEqual(changed["arms"]["internal"]["utility64"]["after"], 504)
        self.assertEqual(changed["vs"]["l0"]["after"]["leaveMin"], 4)
        self.assertEqual(changed["arms"]["internal"]["modePairs"], 4)
        changed["arms"]["internal"]["utility64"]["early"] = 512
        self.assertFalse(g.flags(changed)["mainPass"])

    def test_balance(self):
        rates = [[1, 15], [6, 10], [10, 6], [15, 1]] * 2
        modes = [[[0, 0, 0], [1, 0, 0]]] * 4 + [[[0, 0, 1], [1, 0, 1]]] * 4
        g._check_design(modes, rates)
        rates[0] = [6, 15]
        with self.assertRaises(ValueError):
            g._check_design(modes, rates)

    def test_subgroups(self):
        cases, rows = toy()
        rows["internal"]["early"][0][1][0] = 1
        rows["internal"]["bits"][0][1][0][1] = 0
        with (
            patch.object(g, "ROWS", 4),
            patch.object(g, "_observations", return_value=cases),
        ):
            summary = g.grade({}, {}, rows)
        f = g.flags(summary)
        self.assertEqual(len(f), 542)
        self.assertTrue(f["usedSource_clearSensitive"])
        self.assertTrue(f["usedSource_ambiguous"])
        self.assertFalse(f["usedCommand_weakNegative"])
        self.assertFalse(f["activeEqual_clearFlat"])
        self.assertFalse(f["present_clearFlat"])
        self.assertFalse(f["usedSource_clearFlat"])
        self.assertTrue(f["activeBetter_weakNegative"])
        self.assertTrue(f["activeUtilityBetter_strongPositive"])
        self.assertTrue(f["activeLost_strongPositive"])
        self.assertFalse(f["activeLost_weakNegative"])
        self.assertFalse(f["present_strongNegative"])
        self.assertEqual(
            summary["arms"]["internal"]["panels"]["strongPositive"]["net"], 2
        )
        self.assertEqual(
            summary["arms"]["internal"]["panels"]["clearSensitive"]["utilityChange64"],
            252,
        )
        self.assertFalse(f["strongNegativeAll"])

    def test_diagnostics_strict(self):
        _, rows = toy()
        rows["internal"]["sensitive"][1][0] = 2
        with patch.object(g, "ROWS", 4), self.assertRaisesRegex(ValueError, "integer"):
            g._validate_predictions(rows)
