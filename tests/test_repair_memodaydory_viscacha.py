import unittest
from types import SimpleNamespace as Box

import rtm_repair_memodaydory_viscacha as v
import torch


def frame(value):
    x = torch.full((2, 8), float(value), dtype=torch.float64)
    return Box(hidden=x.clone(), x=x, u=x, q=x, cache=Box(state=x, tail=x))


class ViscachaTest(unittest.TestCase):
    def test_tie_and_threshold(self):
        a, b = frame(0), frame(0)
        b.hidden[0, 1] = v.TOL
        b.hidden[1, :2] = 1
        self.assertEqual(
            v.counts(v.changes(a, b)), {"decision": 1, "hidden": 1, "state": 0}
        )

    def test_onset(self):
        zero = frame(0).x
        one = zero.clone()
        one[0] = 1
        self.assertEqual(
            v.onset([zero, zero, zero], [zero, one, one]), {"1": 1, "none": 1}
        )
        with self.assertRaises(ArithmeticError):
            v.errors(zero, zero * float("nan"))

    def test_chain_uses_previous_endpoints(self):
        before = [frame(1), frame(1), frame(1)]
        after = [frame(2), frame(2), frame(2)]
        calls = []

        def repair(stack, current, replacement, method):
            self.assertEqual(method, "map")
            self.assertEqual(set(replacement), {0, 2})
            calls.append(float(current[2].x[0, 0]))
            return {2: frame(float(replacement[2][0, 0]) + 0.25)}

        row, _ = v.chain(Box(repair=repair), None, before, after, (0, 2))
        self.assertEqual(calls, [1, 2.25, 1.25])
        self.assertEqual(row["phases"]["withdraw"]["max_abs"]["tail"], 0.25)
        self.assertEqual(row["phases"]["edit"]["restored"]["state"], 0)

    def test_restored_means_changed_and_correct(self):
        before, after = frame(1), frame(1)
        after.hidden[1, 2] = 2
        changed = v.changes(before, after)
        row = v.audit({0: after}, [after], changed)
        self.assertEqual(row["restored"], {"decision": 1, "hidden": 1, "state": 0})
        with self.assertRaises(ValueError):
            v.audit({}, [after], changed)

    def test_new_token(self):
        old = [frame(0), frame(0), frame(0)]
        actual = [frame(0), frame(1), frame(1)]
        actual[-1].hidden[0, 4] = 3
        row = v.changed_input({2: old[-1]}, old, actual, 1, {"1": 2})
        self.assertEqual(row["x"], {"1": 2, "none": 0})
        self.assertEqual(row["final_error"]["decision"], 1)
