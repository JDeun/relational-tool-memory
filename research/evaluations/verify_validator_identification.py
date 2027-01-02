"""Independent proof by partitioning observable histories, with no policy imports."""

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path


def codebook():
    return ["0" * d + "1" * (4 - d) for d in range(5)]


def signature(d):
    return "".join(str(int(d < t)) for t in range(1, 4)) + str(int(d == 4))


def check(record):
    assert record["jsonschema"] == "4.26.0"
    worlds = record["worlds"]
    assert len(worlds) == 5
    groups = defaultdict(list)
    codes = codebook()
    for d, world in enumerate(worlds):
        assert (
            world["dialect"]
            == "Draft" + ("4", "6", "7", "201909", "202012")[d] + "Validator"
        )
        assert world["probes"] == codes[d]
        assert world["tasks"] == signature(d)
        assert world["controls"] == "10"
        assert len(world["histories"]) == 5
        for e, row in enumerate(world["histories"], -1):
            bits = int(codes[d], 2) ^ (0 if e < 0 else 8 >> e)
            assert row["error_index"] == e and row["report"] == f"{bits:04b}"
            groups[row["report"]].append((d, row))
    sizes = Counter(len(group) for group in groups.values())
    assert max(sizes) <= 3
    totals = {}
    for mode in ("fixed", "per_report", "adaptive"):
        stats = []
        for b in range(3):
            outcomes = Counter(correct=0, calls=0, clean_correct=0, clean_calls=0)
            decision = {}
            for report, group in groups.items():
                for d, row in group:
                    attempt = row["runs"][mode][b]
                    trace = attempt["checks"]
                    assert len(trace) <= b
                    path = []
                    for j, bit in trace:
                        assert j in range(4) and j not in path
                        assert bit == int(codes[d][j])
                        key = (report, tuple((c, codes[d][c]) for c in path))
                        assert decision.setdefault(key, j) == j
                        path.append(j)
                    assert (
                        decision.setdefault(
                            (report, tuple((c, codes[d][c]) for c in path)), None
                        )
                        is None
                    )
                    if mode != "adaptive":
                        key = ("all" if mode == "fixed" else report, "path")
                        assert decision.setdefault(key, path) == path
                    viable = [
                        k
                        for k, _ in group
                        if all(codes[k][j] == codes[d][j] for j in path)
                    ]
                    assert attempt["guess"] == min(viable)
                    assert attempt["prediction"] == signature(min(viable))
                    correct = int(attempt["prediction"] == worlds[d]["tasks"])
                    outcomes.update(correct=correct, calls=len(path))
                    if row["error_index"] < 0:
                        outcomes.update(clean_correct=correct, clean_calls=len(path))
            if mode == "fixed":
                # Count distinct observable leaves of every fixed subset.
                leaves = []
                for n in range(b + 1):
                    for cols in itertools.combinations(range(4), n):
                        leaves.append(
                            (
                                sum(
                                    len(
                                        {tuple(codes[d][j] for j in cols) for d, _ in g}
                                    )
                                    for g in groups.values()
                                ),
                                -25 * n,
                            )
                        )
                cap, negative_calls = max(leaves)
                minimum = -negative_calls
            else:
                cap = sum(min(n, 2**b) * count for n, count in sizes.items())
                # Size-2 groups need one call each. Three unique predictions
                # require lengths 1,2,2 or two calls for all in a fixed batch.
                minimum = (
                    0
                    if b == 0
                    else 2 * sizes[2]
                    + sizes[3] * (3 if b == 1 else (5 if mode == "adaptive" else 6))
                )
            assert outcomes["correct"] == cap and outcomes["calls"] == minimum
            stats.append(dict(outcomes, budget=b))
        totals[mode] = stats
    return {
        "group_sizes": dict(sizes),
        "policies": totals,
        "signatures": [
            [w[k] for k in ("dialect", "probes", "tasks", "controls")] for w in worlds
        ],
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "results" / "rtm-validators-492"
    result = check(json.loads((root / "transcript.json").read_text()))
    print(json.dumps(result, indent=2, sort_keys=True))
