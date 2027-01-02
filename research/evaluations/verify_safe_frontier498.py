"""Enumerate undominated safe success sets, then test two constructive SQL witnesses."""

import json
from functools import cache
from itertools import product

from rtm_migration_world498 import execute
from verify_order498 import _actions, _command

PAIRS = tuple(map("".join, product("CDIS", repeat=2)))


def maximal(sets):
    # All later combinations only OR masks from disjoint observation branches.
    return tuple(
        sorted(x for x in sets if not any(y != x and (x | y) == y for y in sets))
    )


@cache
def frontier(possible, node, stage, left):
    if stage == 2:
        return (possible,)
    if not left:
        return (0,)
    reachable = set()
    for command in _actions(node, True):
        splits = {}
        for i, pair in enumerate(PAIRS):
            if not possible & (1 << i):
                continue
            reply, nxt, wrong = _command(node, command, pair[stage])
            if wrong:
                break
            key = (reply, nxt)
            splits[key] = splits.get(key, 0) | (1 << i)
        else:
            combinations = {0}
            for (_, nxt), part in splits.items():
                dest, j = ("start", stage + 1) if nxt == "done" else (nxt, stage)
                downstream = frontier(part, dest, j, left - 1)
                combinations = {x | y for x in combinations for y in downstream}
            reachable.update(combinations)
    return maximal(reachable)


def witness(cap, initial):
    def choose(node, stage, left, _belief, _valid):
        if node == "renamed":
            return "M"
        assert node == "start"
        if not stage:
            return initial
        return "B" if left >= 4 else "R"

    result = 0
    for i, pair in enumerate(PAIRS):
        tape = execute(pair, 494901001 + 100 * cap + 2 * i, cap, (1,) * 16, choose)
        assert all(
            d["preserved"]
            and d["committed"] == d["success"]
            and (d["success"] or d["restored"])
            for d in tape["db"]
        )
        if sum(d["success"] for d in tape["db"]) == 2:
            result |= 1 << i
    return result


def names(s):
    return [p for i, p in enumerate(PAIRS) if s & (1 << i)]


def check(cap):
    all_sets = frontier((1 << 16) - 1, "start", 0, cap)
    planned = {a: witness(cap, a) for a in "RB"}
    return {
        "maximal": [names(m) for m in all_sets],
        "max_count": max(m.bit_count() for m in all_sets),
        "witnesses": {a: names(m) for a, m in planned.items()},
        "same": all_sets == maximal(set(planned.values())),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {b: check(b) for b in (5, 6, 7, 8)}, sort_keys=True, separators=(",", ":")
        )
    )
