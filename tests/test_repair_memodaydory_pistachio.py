import unittest

import rtm_repair_memodaydory_pistachio as p


def constant_tree(row):
    # Reverse on the first experiment and only after D=+1 on the second.
    leaf = {"w": [0] * 8, "policy": [row] * 8}
    return {
        "a": [-1, -1, -1, -1],
        "children": [
            {"a": [1, 1, 1, wire], "children": [leaf, leaf]} for wire in (1, -1)
        ],
    }


class PistachioTest(unittest.TestCase):
    def test_adaptive_calibration_count_and_cost_free_stop(self):
        tree = constant_tree([0, 3, 0, 0, 0, 0])
        masses = p.integrate(tree, (0, 0, 0))
        self.assertEqual(
            p.metrics(masses, 32**2 * p.a.SCALE),
            {
                "calibration_flips": "49/32",
                "joint": "1/4",
                "calls": "0",
                "flip": "0",
                "net": "1/4",
            },
        )

    def test_answers_use_history_order(self):
        policy = [[0, i // 2, 0, 0, 0, 0] for i in range(8)]
        row = p.prediction(policy, (1, 1, 1), 0)
        # Guessing U,V ignores W and succeeds with (12/16)(11/16).
        self.assertEqual(p.metrics(row, p.a.SCALE)["joint"], "33/64")

    def test_response_signs_and_wire(self):
        # Guess -- on D=- and ++ on D=+. The mean E is 1/2, giving
        # (16+5+3)/64 for the normal wire and (16+5-3)/64 for the reverse.
        for row, hit, flip, net in (
            ([1, 2, 0, 3, 1, 1], "3/8", "0", "23/64"),
            ([-1, 2, 1, 1, 0, 3], "9/32", "1", "17/64"),
        ):
            scores = p.prediction([row] * 8, (0, 0, 1), 0)
            stats = p.metrics(scores, p.a.SCALE)
            self.assertEqual(stats["joint"], hit)
            self.assertEqual(stats["calls"], "1")
            self.assertEqual(stats["flip"], flip)
            self.assertEqual(stats["net"], net)

    def test_scenarios_include_unchanged_draws(self):
        old = (1, 0, 1)
        cases = p.scenarios(old)
        self.assertEqual(cases["role"], {(0, 0, 1): 16})
        self.assertEqual(cases["wire"], {(1, 0, 0): 16})
        self.assertEqual(cases["bias"], {(1, 1, 1): 16})
        self.assertEqual(cases["all"], {(0, 1, 0): 16})
        self.assertEqual(cases["reset"][old], 2)
        self.assertEqual(cases["mix"][old], 9)
        for distribution in cases.values():
            self.assertEqual(sum(distribution.values()), 16)

    def test_bundle_alignment_and_equal_weight(self):
        tree = constant_tree([-1, 2, 1, 1, 0, 3])
        entries = [{"id": i, "models": {"toy": tree}} for i in (1, 0)]
        result = p.report(entries, [(0, 0, 0), (0, 0, 1)])
        rows = result["bundles"]
        self.assertEqual([row["id"] for row in rows], [0, 1])
        self.assertEqual(rows[0]["scores"]["same"]["toy"]["joint"], "3/8")
        self.assertEqual(rows[1]["scores"]["same"]["toy"]["joint"], "9/32")
        self.assertEqual(result["aggregate"]["same"]["toy"]["joint"], "21/64")
        with self.assertRaises(ValueError):
            p.report(entries * 2, [(0, 0, 0)] * 4)
