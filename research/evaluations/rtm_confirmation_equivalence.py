"""Exhaustible call-budget check for confirming two independently varying roles."""

import argparse
import json
from collections import Counter
from itertools import combinations, product

from rtm_model.discovery import Evidence
from rtm_model.schema_relation import confirmation_candidates

AXES = ("first", "second")
CORNERS = tuple(range(4))
MEASURED = {"first": (0, 0, 1, 1) * 2, "second": (0, 1, 0, 1) * 2}
POINTS = (("same-input",),) * 8


def set_bits(mask):
    return {index for index in CORNERS if mask & (1 << index)}


def reference(mask, previous, eligible):
    outcomes = set_bits(mask)
    edges = {index: {axis for axis, flip in zip(AXES, (2, 1), strict=True)
                     if (index in outcomes) != ((index ^ flip) in outcomes)} for index in CORNERS}
    verified = set().union(*(edges[index] for index in previous))
    remaining = set().union(*(edges[index] for index in eligible)) - verified
    optimal = next(size for size in range(len(eligible) + 1)
                   if any(remaining <= set().union(*(edges[point] for point in selection))
                          for selection in combinations(eligible, size)))
    return edges, verified, remaining, optimal


def compare(mask, previous, eligible):
    edges, verified, reachable, optimal = reference(mask, previous, eligible)
    observed = [(str(index), Evidence(index, (mask >> index) & 1)) for index in CORNERS]
    observed.extend((f"old-{index}", Evidence(index, (mask >> index) & 1, "intervention")) for index in sorted(previous))
    applied = set()
    while candidate := next(((point, channels) for point, channels in confirmation_candidates(POINTS, MEASURED, observed)
                             if point >= 4 and point - 4 in eligible and point - 4 not in applied), None):
        point, channels = candidate
        corner = point - 4
        independent = edges[corner] - verified
        assert independent and set(channels) == independent, (mask, previous, eligible, candidate)
        observed.append((f"new-{corner}", Evidence(point, (mask >> corner) & 1, "intervention")))
        verified.update(independent)
        applied.add(corner)
    assert reachable <= verified and len(applied) == optimal, (mask, previous, eligible, reachable, applied, optimal)
    return optimal


def run(commit):
    counts = Counter(compare(mask, set_bits(previous), set_bits(eligible))
                     for mask, previous, eligible in product(range(16), repeat=3))
    return {"run": 465, "releaseCommit": commit, "truthTables": 16, "previousMasks": 16, "approvedMasks": 16,
            "cases": sum(counts.values()), "optimalCalls": dict(sorted(counts.items())), "exactAgreement": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.release_commit), indent=2, sort_keys=True))
