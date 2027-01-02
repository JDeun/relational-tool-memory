"""Independent exact enumeration for the two-target, four-helper CSV study."""

import csv
import hashlib
import json
import lzma
import math
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-triplets-505"
NAMES = {
    "memory",
    "separate",
    "limited",
    "retrained",
    "external",
    "fixed",
    "misbound",
    "lookup0",
    "lookup1",
    "lookup2",
    "lookup3",
    "exchanged",
    "corrected",
    "withdrawn",
    "reapplied",
}
X = list(product([0, 1], repeat=4))
INDEX = list(product([0, 1], repeat=2))


def bits(rule, x):
    u, v, w, a, b = rule
    return (int((x[u] != x[v]) == a), int((x[u] != x[w]) == b))


def required(rule):
    hist = [list(x + bits(rule, x)) for x in X]
    for i, j in combinations(range(6), 2):
        assert Counter((r[i], r[j]) for r in hist) == dict.fromkeys(INDEX, 4)
    return hist


def exact(count, hist):
    # Every observation pattern represented in full. Sum the largest class counts.
    best = -1
    for probes in combinations(range(4), count):
        groups = {}
        for r in hist:
            g = tuple(r[i] for i in probes)
            groups.setdefault(g, Counter())[tuple(r[4:])] += 1
        value = sum(max(col.values()) for col in groups.values())
        best = max(best, value)
    return best


def values(pair):
    rows = ("ka,xb;yc", "ud;ve,wf")
    return [
        next(csv.reader([raw], delimiter=",;"[v], strict=True))[1]
        for raw, v in zip(rows, pair, strict=True)
    ]


def grading(plan, run, x, target):
    ps = plan["probes"]
    assert all(type(i) is int and i in range(4) for i in ps)
    assert ps == sorted(set(ps)) and len(plan["choices"]) == 2 ** len(ps)
    assert all(tuple(g) in INDEX for g in plan["choices"])
    assert 0 <= plan["expected"] <= 1 + 1e-6
    calls, choice, predicted = run
    assert calls == [[i, x[i]] for i in ps]
    code = int("0" + "".join(str(x[i]) for i in ps), 2)
    assert choice == plan["choices"][code]
    assert predicted == values(choice)
    a, b = [i == j for i, j in zip(predicted, values(target), strict=True)]
    assert (a, b) == tuple(i == j for i, j in zip(choice, target, strict=True))
    return Counter(a=int(a), b=int(b), both=int(a and b), probes=len(calls))


def score_one(rule, trial):
    hist = required(rule)
    assert trial["history"] == hist
    assert [exact(b, hist) for b in range(4)] == [4, 4, 8, 16]
    plans, runs, journal = trial["plans"], trial["runs"], trial["journal"]
    assert (
        len(journal) == 5
        and journal[0] == journal[2] == journal[4]
        and journal[1] == journal[3]
    )
    assert set(runs) == set(plans) == NAMES
    scores = {}
    for k, p in plans.items():
        assert len(runs[k]) == 16
        assert len(p["probes"]) == (int(k[-1]) if k.startswith("lookup") else 3)
        if k == "fixed":
            assert p["probes"] == [0, 1, 2]
        s = Counter()
        for x, r in zip(X, runs[k], strict=True):
            s.update(grading(p, r, x, bits(rule, x)))
        scores[k] = s
    assert [scores["lookup" + str(i)]["both"] for i in range(4)] == [4, 4, 8, 16]
    clean = runs["memory"]
    assert clean == runs["corrected"] == runs["reapplied"]
    assert runs["exchanged"] == runs["withdrawn"]
    diag = Counter()
    for org, changed, ext in zip(
        clean, runs["exchanged"], runs["external"], strict=True
    ):
        assert org[0] == changed[0]
        aa = org[1][0] != changed[1][0]
        bb = org[1][1] != changed[1][1]
        diag.update(
            a_switched=int(aa),
            b_switched=int(bb),
            only_a=int(aa and not bb),
            external_difference=int(org != ext),
            restored=1,
        )
    diag.update(
        exact_subset=int(set(plans["memory"]["probes"]) == set(rule[:3])),
        fully_correct=int(scores["memory"]["both"] == 16),
        state_replaced=int(journal[0] != journal[1]),
    )
    return scores, diag


def score(repeat):
    blob = (ROOT / ("ab"[repeat] + ".json.xz")).read_bytes()
    data = json.loads(lzma.decompress(blob))
    assert data["seed"] == 505201001 + repeat
    for key in ("loss", "control", "alternative"):
        assert len(data[key]) == 160 and all(math.isfinite(x) for x in data[key])
    all_rules = [(*p, *c) for p in permutations(range(4), 3) for c in INDEX]
    scores = {k: Counter() for k in NAMES}
    held_counts = {k: Counter() for k in NAMES}
    novel = 0
    for name in ("limited", "retrained"):
        assert all(
            t["plans"][name] == data["trials"][0]["plans"][name] for t in data["trials"]
        )
    checks = Counter()
    for r, t in zip(all_rules, data["trials"], strict=True):
        s, c = score_one(r, t)
        for name, row in s.items():
            scores[name].update(row)
        checks.update(c)
        if any({r[0], v} in ({0, 1}, {2, 3}) for v in r[1:3]):
            novel += 1
            for k in NAMES:
                held_counts[k].update(s[k])
    assert novel == 64
    n = len(X) * len(all_rules)
    error = max(t["probability_error"] for t in data["trials"])
    tests = {
        "at_ceiling": scores["memory"]["both"] == n,
        "reduced": all(
            scores[k]["a"] == scores[k]["b"] == n // 2 and scores[k]["both"] == n // 4
            for k in ("limited", "retrained")
        ),
        "causal": checks["only_a"] == n,
        "restored": checks["restored"] == n,
        "external": checks["external_difference"] == 0 and error <= 2.0e-10,
    }
    return {
        "seed": data["seed"],
        "sha256": hashlib.sha256(blob).hexdigest(),
        "n": n,
        "checks": checks,
        "max_probability_error": error,
        "counts": scores,
        "untrained_pairs": held_counts,
        "untrained_n": novel * 16,
        "tests": tests,
        "final_loss": data["loss"][-1],
        "final_control_loss": data["control"][-1],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            [score(i) for i in (0, 1)], sort_keys=True, indent=2, allow_nan=False
        )
    )
