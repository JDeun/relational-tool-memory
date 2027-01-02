"""Hand calculations and an independent primitive-by-primitive decision tree."""

import unittest
from itertools import product

from rtm_secure_plan498 import safe_actions, safe_plan

PAIRS = tuple(product("CDIS", repeat=2))


def mass(**prior):
    return tuple(prior.get(a + b, 0) for a, b in PAIRS)


def single(node, a, m):
    # Replies and forced primitive continuations, independent of branch().
    if node.startswith("."):
        return "+", "end" if len(node) == 2 else "." + node[2:]
    if node in ("start", "retry"):
        if a == "B":
            return "+", ".MXK"
        if a == "R":
            return ("!", ".BMXK") if m == "I" else ("+", "renamed")
        return ("+", ".RK") if m == "D" else ("!", "retry")
    if a == "M":
        return "+", ".K"
    if a == "P":
        return m, ".K" if m == "C" else ".MK"
    if m == "S":
        raise AssertionError("silent wrong commit")
    return ("!", ".MK") if m == "D" else ("+", "end")


def tree(pop, left, node="start", stage=0):
    legal = {"start": "RBM", "retry": "RB", "renamed": "KMP"}
    opts = legal[node] if node in legal else node[1]
    if node == "renamed" and any(pair[stage] == "S" for pair in pop):
        opts = "MP"
    ans = []
    for a in opts:
        utility = -sum(pop.values())
        buckets = {}
        for pair, n in pop.items():
            signal, next_node = single(node, a, pair[stage])
            if next_node == "end" and stage == 1:
                utility += 100 * n
            elif left > 1:
                key = (
                    (signal, "start", 1)
                    if next_node == "end"
                    else (signal, next_node, stage)
                )
                buckets.setdefault(key, {})[pair] = n
        for (_, nxt, j), part in buckets.items():
            utility += max(tree(part, left - 1, nxt, j))
        ans.append(utility)
    return tuple(ans)


class SecurePlanTest(unittest.TestCase):
    def test_support_not_frequency_or_reward(self):
        w = mass(CC=10000, SC=1)
        self.assertEqual(safe_actions("renamed", 0, w), "MP")
        self.assertEqual(safe_actions("renamed", 1, w), "KMP")
        self.assertEqual(safe_plan("renamed", 0, 1, w, valid=1), (-10001, -10001))
        self.assertEqual(safe_plan("renamed", 1, 1, w), (99 * 10001, -10001, -10001))
        self.assertEqual(safe_plan("renamed", 1, 1, mass(CS=1)), (-1, -1))
        self.assertEqual(safe_plan("renamed", 1, 2, mass(CS=1)), (98, -2))

    def test_no_safe_two_call_job_with_full_support(self):
        # Every possible prior stage observation leaves S possible next.
        # R,K is the only two-call completion, so each stage costs >=3.
        for w in ((1,) * 16, tuple(range(1, 17))):
            self.assertEqual(safe_plan("start", 0, 5, w), (-5 * sum(w),) * 3)
            # R then M succeeds in three calls for each non-I mode.
            self.assertEqual(
                safe_plan("start", 0, 6, w)[0],
                100
                * sum(n for pair, n in zip(PAIRS, w, strict=True) if "I" not in pair)
                - 6 * sum(w),
            )

    def test_two_copies_fit_eight_calls(self):
        for pair in PAIRS:
            for m in pair:
                node = "start"
                for a in "BMXK":
                    _, node = single(node, a, m)
                self.assertEqual(node, "end")
        # Uniform support makes the second copy optimal after the first.
        self.assertEqual(safe_plan("start", 0, 8, (1,) * 16)[1], 16 * 92)

    def test_suffix_reoptimized(self):
        # S remains possible in stage two even after observing the first.
        # Spending four calls on B leaves two: bare K cannot be used there.
        self.assertEqual(safe_plan("start", 0, 6, mass(CC=999, CS=1))[1], -6000)
        self.assertEqual(safe_plan("start", 0, 6, mass(CC=1000))[1], 94000)

    def test_exhaustive_primitive_trees(self):
        for w in (
            (1,) * 16,
            tuple(range(16, 0, -1)),
            mass(CC=8, SS=1),
            mass(CI=3, SC=1),
            mass(DD=1, IC=2),
        ):
            pop = {p: n for p, n in zip(PAIRS, w, strict=True) if n}
            for left in range(1, 10):
                self.assertEqual(safe_plan("start", 0, left, w), tree(pop, left))
