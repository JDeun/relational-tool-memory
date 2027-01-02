"""Locate lost opportunities by fixing actual tests one at a time."""

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from rtm_overlap_prior import Direct, empirical


def score_two(catalog, weights, labels, i, j):
    cells = defaultdict(Counter)
    for hits, mass, label in zip(catalog, weights, labels, strict=True):
        cells[hits[i], hits[j]][label] += mass
    table = {k: min(c, key=lambda a: (-c[a], a)) for k, c in cells.items()}
    branches = [
        sum(max(c.values()) for k, c in cells.items() if k[0] == bit) for bit in (0, 1)
    ]
    return branches, table


def tree(hits, weights, labels):
    value = [{} for _ in range(len(hits[0]))]
    for i, j in combinations(range(len(value)), 2):
        for a, b in ((i, j), (j, i)):
            value[a][b] = score_two(hits, weights, labels, a, b)
    optimum = []
    policy = []
    for candidates in value:
        q = [
            min(candidates, key=lambda j: (-candidates[j][0][bit], j)) for bit in (0, 1)
        ]
        optimum.append(sum(candidates[j][0][k] for k, j in enumerate(q)))
        policy.append(q)
    first = optimum.index(max(optimum))
    return value, optimum, (first, policy[first])


def evaluate(records, weights, labels, oracle, program):
    values, max_second, _ = oracle
    maps, _, (primary, pair) = program
    first = records[0][2]
    seconds = {}
    s = direct = gain = loss = 0
    replayed = True
    matched = 0
    for row in records:
        _, now, i, a, j, b, pred = row
        assert first == i and seconds.setdefault(a, j) == j
        alternative = maps[i][j][1][a, b]
        replayed &= i == primary and j == pair[a] and alternative == pred
        hit = pred == labels[now]
        other = alternative == labels[now]
        n = weights[now]
        s += n * hit
        direct += n * other
        gain += n * (hit and not other)
        loss += n * (other and not hit)
        matched += n * (alternative == pred)
    u = max(max_second)
    v = max_second[first]
    w = sum(values[first][j][0][a] for a, j in seconds.items())
    assert u >= v >= w >= max(s, direct)
    assert direct + gain - loss == s
    return {
        "ceiling": u,
        "after_first": v,
        "after_second": w,
        "actual": s,
        "first_cost": u - v,
        "second_cost": v - w,
        "decision_cost": w - s,
        "same_tests_direct": direct,
        "gained": gain,
        "lost": loss,
        "same_answers": matched,
    }, replayed


def contrast(x, y, weights, labels):
    counts = Counter()
    rival = {r[1]: r for r in y}
    for r in x:
        other = rival[r[1]]
        n = weights[r[1]]
        truth = labels[r[1]]
        counts["first"] += n * (r[2] != other[2])
        counts["second"] += n * (r[4] != other[4])
        counts["different"] += n * (r[-1] != other[-1])
        counts["gain"] += n * (r[-1] == truth != other[-1])
        counts["loss"] += n * (r[-1] != truth == other[-1])
    return counts


def measure(catalog, limits, result):
    estimates = Direct(empirical(catalog["train"]))
    out = {}
    for tag, panel in result["panels"].items():
        hits = [r["hits"] for r in catalog[tag]]
        labels = [2 * r["labels"][0] + r["labels"][1] for r in catalog[tag]]
        methods = {k: Counter() for k in panel["rows"]}
        by_tag = {"06": Counter(), "17": Counter()}
        for ident, mass in panel["mass"].items():
            old = int(ident)
            direct = tree(hits, estimates.prior(old, "program").tolist(), labels)
            oracle = tree(hits, mass, labels)
            grouped = {
                name: [row for row in rows if row[0] == old]
                for name, rows in panel["rows"].items()
            }
            for name, rows in grouped.items():
                scores, match = evaluate(rows, mass, labels, oracle, direct)
                if name == "program":
                    assert match
                assert scores["ceiling"] == limits[tag]["per_old"][ident][-1]
                methods[name].update(scores)
            for k, totals in by_tag.items():
                totals.update(
                    contrast(grouped["q" + k], grouped["erase" + k], mass, labels)
                )
        for k, counts in by_tag.items():
            assert counts["first"] == 0
            assert (
                methods["q" + k]["actual"] - methods["erase" + k]["actual"]
                == counts["gain"] - counts["loss"]
            )
        out[tag] = {"methods": methods, "writes": by_tag}
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    report = measure(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:]))
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))
