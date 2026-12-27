"""Identify a question dictionary from complete context-response pairs."""

import json
from itertools import combinations, permutations

import rtm_repair_memodaydory_junglecrow as j

PERMS = tuple(permutations(j.ALL))


def equivalent(permutation, states):
    return tuple(tuple(j.task(*s)[k] for k in permutation) for s in states)


def partition(states):
    groups = {}
    for p in PERMS:
        groups.setdefault(equivalent(p, states), []).append(p)
    return list(groups.values())


def experiment(states):
    size = len(partition(states))
    for k in range(len(states) + 1):
        options = [z for z in combinations(states, k) if len(partition(z)) == size]
        if options:
            break
    return {
        "classes": size,
        "multiplicity": sorted({len(g) for g in partition(states)}),
        "minimal": k,
        "example": options[0],
        "subsets": len(options),
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                key: experiment(rows)
                for key, rows in (
                    ("all", j.MASKS),
                    ("stable", [s for s in j.MASKS if s[1] == s[2]]),
                    ("changed", [s for s in j.MASKS if s[1] != s[2]]),
                )
            },
            sort_keys=True,
        )
    )
