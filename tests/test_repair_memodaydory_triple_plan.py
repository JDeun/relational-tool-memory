"""Small synthetic hypothesis tables for the two planning implementations."""

import unittest
from unittest.mock import Mock, call

import numpy as np
from rtm_repair_memodaydory_triple_exact import values
from rtm_repair_memodaydory_triple_plan import METHODS, Plan


class TriplePlan(unittest.TestCase):
    def test_branches_and_lexicographic_fixed_tie(self):
        p = [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 1]]
        y = [[0, 0], [0, 1], [1, 0], [1, 1]]
        plan = Plan(p, y)
        self.assertEqual(plan.search(plan.root, 2), ((8, 4, 4), 0))
        self.assertEqual(plan.fixed(2), ((6, 2, 3), (0, 1)))
        for i, row in enumerate(p):
            oracle = Mock(side_effect=row.__getitem__)
            path, mask, bits = plan.diagnose("adaptive", 2, oracle)
            second = 1 if row[0] == 0 else 2
            self.assertEqual(oracle.call_args_list, [call(0), call(second)])
            self.assertEqual(path, [(0, row[0]), (second, row[second])])
            self.assertEqual(mask, 1 << i)
            self.assertEqual(bits, tuple(y[i]))

    def test_greedy_and_balanced_distinct_first_actions(self):
        p = [[0, 1, 0], [0, 0, 1], [1, 0, 0], [1, 0, 0]]
        plan = Plan(p, [[1], [0], [0], [0]])
        # Probe 1 resolves the goal immediately. Probe 0 splits evenly.
        for method, expected in (("greedy", 1), ("balanced", 0)):
            trace, _, _ = plan.diagnose(method, 1, p[0].__getitem__)
            self.assertEqual(trace, [(expected, p[0][expected])])
        # Probes 1 and 2 split the remaining pair equally.
        trace, _, _ = plan.diagnose("balanced", 4, p[0].__getitem__)
        self.assertEqual(trace, [(0, 0), (1, 1)])
        trace, _, _ = plan.diagnose("greedy", 4, p[0].__getitem__)
        self.assertEqual(trace, [(1, 1)])

    def test_duplicate_observations_and_early_stop(self):
        p = [[0, 1], [0, 1], [1, 0]]
        plan = Plan(p, [[0, 1], [1, 1], [1, 0]])
        self.assertEqual(plan.read(0), (-1, -1))
        self.assertEqual(plan.leaf(0), (0, 0, 0))
        self.assertEqual(plan.leaf(3), (2, 0, 1))
        for method in METHODS:
            observe = Mock(return_value=False)
            self.assertEqual(plan.diagnose(method, 0, observe), ([], 7, (-1, -1)))
            observe.assert_not_called()
            path, mask, bits = plan.diagnose(method, 4, observe)
            observe.assert_called_once_with(0)
            self.assertEqual((path, mask, bits), ([(0, 0)], 3, (-1, 1)))
            # A unanimous target need not imply a uniquely identified hypothesis.
            constant = Plan([[0], [0]], [[1], [1]])
            self.assertEqual(constant.diagnose(method, 4, observe), ([], 3, (1,)))
            observe.assert_called_once_with(0)

    def test_exact_objectives_and_realized_partitions(self):
        rng = np.random.default_rng(735)
        for n, d, goals in ((1, 1, 1), (3, 2, 1), (7, 4, 3), (8, 6, 2)):
            p = rng.integers(0, 2, (n, d), dtype=np.int8)
            y = rng.integers(0, 2, (n, goals), dtype=np.int8)
            plan = Plan(p, y)
            for budget in range(5):
                expected = values(p, y, budget)
                self.assertEqual(
                    plan.search(plan.root, budget)[0], expected["adaptive"]
                )
                self.assertEqual(plan.fixed(budget)[0], expected["fixed"])
                for method in METHODS:
                    resolved = identified = 0
                    leaves = set()
                    for i, row in enumerate(p):
                        trace, mask, bits = plan.diagnose(
                            method, budget, row.__getitem__
                        )
                        self.assertLessEqual(len(trace), budget)
                        self.assertEqual(len({k for k, _ in trace}), len(trace))
                        if method == "fixed":
                            chosen = plan.fixed(budget)[1]
                            self.assertEqual(
                                tuple(k for k, _ in trace), chosen[: len(trace)]
                            )
                        matches = set(range(n))
                        for k, reply in trace:
                            self.assertEqual(reply, row[k])
                            matches = {r for r in matches if p[r, k] == reply}
                        self.assertIn(i, matches)
                        self.assertEqual(mask, sum(1 << r for r in matches))
                        for col, bit in enumerate(bits):
                            possible = {y[r, col] for r in matches}
                            self.assertEqual(
                                bit, possible.pop() if len(possible) == 1 else -1
                            )
                            resolved += int(bit >= 0)
                        identified += int(len(matches) == 1)
                        leaves.add(mask)
                    achieved = (resolved, identified, len(leaves))
                    if method in expected:
                        self.assertEqual(achieved, expected[method])
                    else:
                        self.assertLessEqual(achieved, expected["adaptive"])

    def test_invalid_requests(self):
        for p, y in (
            ([], []),
            ([[1]], [[0], [1]]),
            ([[1]], [[-1]]),
            ([[2]], [[1]]),
            ([[0]], [[]]),
        ):
            with self.assertRaises(ValueError):
                Plan(p, y)
        plan = Plan([[0], [1]], [[1], [0]])
        for mode, budget in (
            ("unknown", 1),
            ("adaptive", -1),
            ("greedy", True),
            ("fixed", 5),
        ):
            with self.assertRaises(ValueError):
                plan.diagnose(mode, budget, self.fail)
        with self.assertRaises(ValueError):
            plan.diagnose("balanced", 2, lambda _: 2)
        with self.assertRaises(ValueError):
            plan.restrict(plan.root, 1, 0)
