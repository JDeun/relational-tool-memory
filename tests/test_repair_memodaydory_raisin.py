import unittest
from fractions import Fraction
from unittest.mock import patch

import rtm_repair_memodaydory_raisin as raisin


class RaisinTests(unittest.TestCase):
    def test_one_control_then_call_only_after_a_positive(self):
        # Both branches always answer (--), independent of prediction signals.
        tree = {
            "a": [1, -1, 1, 1],
            "children": [
                {"policy": [[action, 0, 0, 0, 0, 0]] * 8} for action in (0, 1)
            ],
        }
        old = (0, 0, 0)
        self.assertEqual(raisin.score(tree, old, 1)["calls"], Fraction(27, 32))
        self.assertEqual(raisin.score(tree, old, 0)["calls"], Fraction(17, 32))
        self.assertEqual(
            raisin.score(tree, old, Fraction(1, 2)),
            {
                "joint": Fraction(1, 4),
                "calls": Fraction(11, 16),
                "net": Fraction(245, 1024),
            },
        )

    def test_group_order_and_equal_weighting(self):
        entries = [
            {"id": 1, "estimates": {"32": "0", "512": "7/8"}},
            {"id": 0, "estimates": {"32": "1/4", "512": "0"}},
        ]

        def scores(entry, rho):
            self.assertEqual(entry["id"], rho)
            return {
                mode: {"joint": rho, "calls": Fraction(), "net": rho}
                for mode in raisin.MODES
            }

        with patch.object(raisin, "group_scores", scores):
            result = raisin.report(entries, [Fraction(0), Fraction(1)])
        self.assertEqual(result["mae"], {"32": "5/8", "512": "1/16"})
        self.assertEqual(result["groups"][1]["errors"]["512"], "1/8")
        self.assertEqual(result["aggregate"]["half"]["net"], "1/2")

    def test_ambiguous_bundle_and_group_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            raisin.group_scores({"id": 0, "bundles": [{"index": 0}] * 8}, Fraction())
        with self.assertRaises(ValueError):
            raisin.report([{"id": 0}, {"id": 0}], [Fraction(0), Fraction(1)])
