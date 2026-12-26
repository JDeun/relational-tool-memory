import unittest
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import rtm_repair_memodaydory_sentinel_calls as task
from rtm_repair_memodaydory_sentinel_study import events, risk


class Sentinel(unittest.TestCase):
    def test_only_visible_input(self):
        visited = []

        def recv(x, s):
            self.assertNotEqual((x, s), (2, 1))
            visited.append((x, s))
            return (x ^ s) & 1

        row = task.probe(lambda x, s: int(x == 4 and s == 1), recv)
        self.assertEqual(visited, [(2, 0), (4, 0), (4, 1)])
        self.assertEqual(row[9:11], "10")
        self.assertEqual(len(row), 12)

    def test_conditional_placement(self):
        for kind in task.FAMILIES:
            device = task.device(kind, 3, True)

            def h(x, device=device):
                return device(x, 0) ^ device(x, 1)

            self.assertEqual(h(2), 1)
            self.assertEqual(h(4), int(kind == "A"))
            self.assertEqual(h(5), 0)
        with self.assertRaises(ValueError):
            task.device("I", 10, False)(5, 0)

    def test_held_outcome_not_used(self):
        with TemporaryDirectory() as name:
            p = Path(name)
            (p / "predictions.json").write_text("fake")
            with (
                patch.object(task, "worlds", side_effect=AssertionError("touched")),
                self.assertRaises(ValueError),
            ):
                task.run(p, "observe", "bad")
            self.assertFalse((p / "targets.json").exists())

    def test_tail(self):
        for panel in task.PANELS:
            self.assertEqual(task.rates(panel, F(0), 0)["estimate"][0], "0")
            self.assertEqual(task.rates(panel, F(1), 32)["cautious"][0], "1/2")
            for k in (15, 22, 27):
                left = task.rates(panel, F(0), k)
                right = task.rates(panel, F(1), k)
                self.assertNotEqual(left.pop("oracle"), right.pop("oracle"))
                self.assertEqual(left, right)

    def test_risk(self):
        m = {(1, 1): F(2, 3), (1, 0): F(1, 3)}
        out = risk(["1", "1/4", "1/2"], m)
        self.assertEqual(
            (out["brier"], out["abstain"], out["forced"]), (F(1, 4), F(1), F(1, 2))
        )
        out = risk(["1", "1/4", "1/3"], m)
        self.assertEqual(
            (out["brier"], out["abstain"], out["forced"]), (F(1, 3), F(0), F(1, 3))
        )

    def test_guards(self):
        with self.assertRaises(ValueError):
            events(["0"], "0")
        with self.assertRaises(ValueError):
            task.signals((1, 1), (0, 1), (0, 1, 1, 0))
        with self.assertRaises(ValueError):
            task.device("I", 16, False)
        with self.assertRaises(ValueError):
            task.rates("shared", F(0), 33)
