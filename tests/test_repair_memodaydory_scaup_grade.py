import unittest
from unittest.mock import patch

import rtm_repair_memodaydory_scaup_grade as g


def toy():
    cases = []
    for i in range(4):
        meta = (i // 2, 0, 1, 0, i % 2, 0, 0, 0)
        for m in range(2):
            cases.append(g.Case(i, m, meta, m, 1, (1, 0, 1), (0, 1, 0, 1)))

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

    return cases, {name: arm(name) for name in g.ARMS}


class ScaupTest(unittest.TestCase):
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
