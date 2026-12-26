import unittest
from types import SimpleNamespace as Box

import rtm_repair_memodaydory_addax as a
import torch


def frame(value):
    x = torch.full((4, 1), float(value), dtype=torch.float64)
    return Box(x=x, u=x, q=x, hidden=x, cache=Box(state=x, tail=x))


class AddaxTest(unittest.TestCase):
    def test_maxima(self):
        x = torch.arange(16, dtype=torch.float64).reshape(8, 2)
        self.assertEqual(
            a.maxima(x, x * 0).tolist(), [[1, 3], [5, 7], [9, 11], [13, 15]]
        )
        for y in (x[:3], x * float("nan")):
            with self.assertRaises((ValueError, ArithmeticError)):
                a.maxima(x, y)

    def test_count_and_tol(self):
        x = torch.tensor([0, 1, 2, 3], dtype=torch.float64).reshape(4, 1)
        table = {}
        for c in (a.TOL, 1.0):
            a.add(table, "case", 1, "hidden", x * c, torch.zeros_like(x))
        row = table["case"]["1"]["hidden"]
        self.assertEqual(row["count"], [0, 1, 2, 2])
        self.assertEqual(row["max"], [0, 1, 2, 3])

    def test_chained_repairs(self):
        calls = []

        def repair(stack, current, new):
            calls.append(float(current[0].x[0, 0]))
            return [frame(float(new[0, 0]) + 0.25)]

        errors = {}
        a.patch_chain(None, Box(repair=repair), [frame(1)], [frame(2)], (0,), errors)
        self.assertEqual(calls, [1, 2.25, 1.25])
        self.assertEqual(errors["withdraw"]["0"]["tail"]["max"], [0.25] * 4)
        self.assertEqual(errors["withdraw"]["0"]["state"]["restored"], [0] * 4)

    def test_restore_count_excludes_unchanged(self):
        before, after = [frame(1)], [frame(2)]
        after[0].x[3] = 1

        def repair(stack, current, new):
            return after if new is after[0].x else before

        errors = {}
        a.patch_chain(None, Box(repair=repair), before, after, (0,), errors)
        for name in ("edit", "withdraw", "reapply"):
            self.assertEqual(errors[name]["0"]["hidden"]["restored"], [1, 1, 1, 0])

    def test_stale_control(self):
        f = frame(2)

        def emit(net, h, x, u, q, state, count):
            return state + q - x

        table = {}
        a.stale_control(Box(g=Box(emit=emit)), None, table, 5, "old", f.x * 3, f)
        self.assertEqual(table["old"]["5"]["state"]["max"], [4.0] * 4)
        self.assertEqual(table["old"]["5"]["hidden"]["count"], [1] * 4)

    def test_only_current_read_may_change(self):
        left = [frame(2), frame(2)]
        right = [frame(2), frame(2)]
        right[0].hidden = right[0].hidden.clone()
        right[0].hidden[0] = 0
        changes = {}
        errors = {}
        a.interventions(changes, "last", (0, 1), left, right)
        for name in ("edit", "withdraw", "reapply"):
            a.interventions(errors, name, (0, 1), left, left)
        self.assertTrue(a.summary(changes, errors)["last_ok"])
        right[1].hidden[3] = 0
        a.interventions(changes, "last", (0, 1), left, right)
        self.assertFalse(a.summary(changes, errors)["last_ok"])
        self.assertFalse(a.summary(changes, errors)["unrelated_ok"])
