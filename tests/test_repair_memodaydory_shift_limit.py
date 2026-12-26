"""Check separability by enumerating complete synthetic policies."""

import json
import unittest
from itertools import product

import numpy as np
from rtm_repair_memodaydory_shift_limit import ceilings


def _exhaustive(layout, truth, arms, selected, policy):
    # Constant rows are identical for all allowed actions, so enumeration
    # requires only the groups with at least one variable row.
    rows = []
    groups = {}
    for b, pair in np.ndindex(layout.shape):
        slot = int(layout[b, pair])
        tool = slot // 4
        for side in (0, 1):
            pos = (b, pair * 2 + side)
            if policy == "fixed":
                answers = (False, True) if selected[pos] else (arms["read25"][pos],)
            else:
                names = ["positive", "reverse", "erase"]
                if policy == "toolSingle":
                    names.append("single")
                answers = tuple(arms[k][pos] for k in names)
            key = {"pair": slot, "tool": tool, "toolSingle": tool}.get(policy, pos)
            if len(set(answers)) > 1:
                groups[key] = len(answers)
            rows.append((tool, key, truth[pos], answers))

    maximum = np.zeros(17, dtype=np.int64)
    for options in product(*(range(n) for n in groups.values())):
        actions = dict(zip(groups, options, strict=True))
        hits = [0] * 8
        for tool, key, label, answers in rows:
            if answers[actions.get(key, 0)] == label:
                hits[tool] += 1
        total = sum(hits)
        maximum = np.maximum(maximum, [total, *hits, *(total - v for v in hits)])
    return maximum.tolist()


class ShiftLimitTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(898762)
        self.layout = rng.permutation(32).reshape(8, 4)
        self.y = rng.random((8, 8)) > 0.5
        self.selected = np.isin(self.layout, [0, 1, 9]).repeat(2, axis=1)
        self.arms = {
            name: self.y.copy()
            for name in ("positive", "reverse", "erase", "single", "read25", "recent")
        }
        for name in self.arms:
            self.arms[name][self.selected] = rng.random(6) > 0.5
        self.arms["recent"] = ~self.y

    def limits(self, controls=("recent",)):
        return ceilings(self.layout, self.y, self.arms, self.selected, controls)

    def test_global_enumeration(self):
        result = self.limits()
        json.dumps(result, allow_nan=False)
        for name in ("fixed", "row", "pair", "tool", "toolSingle"):
            with self.subTest(policy=name):
                brute = _exhaustive(self.layout, self.y, self.arms, self.selected, name)
                policy = result[name]
                self.assertEqual(policy["hits"], brute[0])
                self.assertEqual(policy["scenarioHits"], brute[1:9])
                self.assertEqual(policy["omissionHits"], brute[9:])
                self.assertEqual(policy["omissionGaps"], brute[9:])
                self.assertTrue(policy["passes"])

    def test_choices_cannot_be_mixed_inside_a_group(self):
        self.selected[:] = True
        for name in ("positive", "reverse", "erase", "read25"):
            self.arms[name] = ~self.y
        self.arms["single"] = self.y.copy()
        for side, name in enumerate(("positive", "reverse")):
            self.arms[name][:, side::2] ^= self.layout == 0
        self.arms["erase"] ^= (self.layout == 1).repeat(2, axis=1)
        result = self.limits()
        self.assertEqual(
            [result[k]["hits"] for k in ("row", "pair", "tool", "toolSingle")],
            [4, 3, 2, 64],
        )
        self.assertEqual(result["fixed"]["hits"], 64)
        self.selected[:] = False
        self.assertEqual(self.limits()["fixed"]["hits"], 0)

    def test_reselect_comparator_after_omitting_a_tool(self):
        self.selected[:] = True
        self.arms["recent"] = self.y.copy()
        self.arms["recent"][:, 0::2] ^= np.isin(self.layout, [0, 6])
        self.arms["other"] = self.y.copy()
        self.arms["other"][:, 1::2] ^= np.isin(self.layout, [8, 9, 10])
        fixed = self.limits(("recent", "other"))["fixed"]
        self.assertEqual(fixed["fullGap"], 2)
        self.assertEqual(fixed["omissionGaps"], [1, 1, 0, 2, 2, 2, 2, 2])
        self.assertFalse(fixed["passes"])
        self.assertTrue(self.limits()["fixed"]["passes"])

    def test_invalid_inputs(self):
        self.layout[1, 0] = self.layout[0, 0]
        with self.assertRaises(ValueError):
            self.limits()
