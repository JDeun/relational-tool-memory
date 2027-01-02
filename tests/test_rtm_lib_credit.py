import unittest

from rtm_lib_credit import alerts, sensitivity, union


class Contribution(unittest.TestCase):
    def test_switch_before_pair(self):
        e = [
            {"inside": float("inf"), "a": float("inf"), "b": float("inf")},
            {"inside": 3.0, "a": 1.0, "b": 4.0},
            {"inside": 1.0, "a": 2.0, "b": 2.0},
        ]
        stats = union([e], ["a", "b"], 1)
        self.assertEqual(
            (stats["unique"], stats["pair_gain"], stats["pairs"]), (1, 1, 1)
        )
        stats = union([e], ["a", "b"], 2)
        self.assertEqual(
            (stats["unique"], stats["pair_gain"], stats["pair_base"]), (0, 0, 1)
        )

    def test_alarm(self):
        bits = {"inside": "101", "current": "011", "linear": "011"}
        a = alerts(
            {"projects": [{"alarm": bits, "events": [{"t": 0}]}]}, [[{"inside": 3}]]
        )
        self.assertEqual(a["inside"], {"alerts": 2, "actual": 1, "one": 0, "ten": 1})

    def test_equal_weight(self):
        p = {"inside": 1, "removed": 2, "current": 2, "linear": 2, "late": 2}
        q = {**p, "inside": 2}
        report = sensitivity([[p, p], [], [q]], 510109905)
        self.assertEqual(report["linear"]["mean"], 0.25)
