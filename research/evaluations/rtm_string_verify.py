"""Independently verify evidence boundaries and score exact strings. No model required."""

import hashlib
import json
import lzma
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median

from rtm_string_search import atoms, build, enumerate_rules, likelihood

ROOT = Path("research/results/rtm-strings-501")
METHODS = (
    "off",
    "memory",
    "reverse",
    "post",
    "outside",
    "base",
    "retrieval",
    "first",
    "matched",
    "fixed_query",
    "no_write",
    "no_probe",
)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def reconstruct(index, task):
    rng = random.Random(500101001 + index)
    pool = list(task["test"])
    rng.shuffle(pool)
    examples = task["support"]
    inputs = [tuple(row) for row, _ in examples + pool]
    known = [s for _, s in examples]
    dirty = known.copy()
    k = rng.randrange(len(dirty))
    s = dirty[k]
    at = rng.randrange(len(s)) if s else 0
    dirty[k] = s[:at] + s[at + 1 :] if s else "?"
    assert len(inputs) == len(set(inputs)) and len(pool) >= 4 and len(known) >= 2
    return inputs, dirty, known, [s for _, s in pool[:-2]], [s for _, s in pool[-2:]]


def compare(pair, y):
    return [pair[0] == y[0], pair[1] == y[1], tuple(pair) == tuple(y)]


def cap(pairs, scores, y):
    # Any perturbation in [-3,3] can improve one pair's relative mass by at most exp(6).
    clusters = defaultdict(list)
    for pair, v in zip(pairs, likelihood(scores), strict=True):
        clusters[tuple(pair)].append(v)
    mass = {k: math.fsum(v) for k, v in clusters.items()}
    target = mass.get(tuple(y), 0.0)
    first = max(mass, key=mass.get)
    ordered = sorted(mass.values(), reverse=True)
    safe_factor = math.exp(6) * (1 + 1e-10)
    return {
        "best": list(first),
        "present": target > 0,
        "possible": target * safe_factor >= ordered[0],
        "forced": (len(ordered) == 1 or ordered[0] > safe_factor * ordered[1]),
        "pairs": len(mass),
    }


def check_event(event, inputs, history, pool, y, primitive):
    n = len(history)
    decisions = event["decisions"]
    assert set(decisions) == set(METHODS)
    candidates, scores, raw = enumerate_rules(inputs, history, primitive)
    ext = [list(v[n:]) for v in candidates]
    assert raw == event["raw"] and ext == event["retained"] and 0 < len(ext) <= 96
    initial = cap([v[-2:] for v in candidates], scores, y)
    metrics = event["metrics"]
    assert set(metrics) == {
        str(d["action"]) for d in decisions.values() if d["action"] >= 0
    }
    # Labels are consulted only here. No unchosen reply is executed.
    archive = build(inputs, list(enumerate(history)), primitive)
    assert len(archive) == raw
    initial["pool"] = any(v[-2:] == tuple(y) for v in archive)
    initial["consistent"] = initial["pool"]
    by_action = {-1: initial}
    for key, item in metrics.items():
        i = int(key)
        assert 0 <= i < len(pool)
        bank, ratings, size = enumerate_rules(
            inputs, history, primitive, (n + i, pool[i])
        )
        pairs = [list(v[-2:]) for v in bank]
        assert size == item["size"] and pairs == item["outputs"]
        by_action[i] = cap(pairs, ratings, y)
        full = build(inputs, [*enumerate(history), (n + i, pool[i])], primitive)
        assert len(full) == size
        by_action[i]["pool"] = any(v[-2:] == tuple(y) for v in full)
        by_action[i]["consistent"] = any(
            v[-2:] == tuple(y) and v[n + i] == pool[i] for v in full
        )
        assert (
            int(by_action[i]["present"])
            <= int(by_action[i]["consistent"])
            <= int(by_action[i]["pool"])
        )
    mem = decisions["memory"]
    off = decisions["off"]
    assert off["before"] == initial["best"]
    assert decisions["first"]["action"] == 0
    assert (
        decisions["matched"]["action"]
        == mem["action"]
        == decisions["no_write"]["action"]
    )
    assert decisions["fixed_query"]["action"] == off["action"]
    assert (
        decisions["no_probe"]["action"] == -1
        and decisions["no_probe"]["after"] == mem["before"]
    )
    assert decisions["no_write"]["prior"] == decisions["no_write"]["post"]
    assert decisions["memory"]["prior"][0] != decisions["memory"]["post"][0]
    out = {}
    for name, d in decisions.items():
        action = d["action"]
        assert isinstance(d["after"], list) and len(d["after"]) == 2
        if action < 0:
            assert d["reply"] is None and name == "no_probe"
        else:
            assert 0 <= action < len(pool) and pool[action] == d["reply"]
            assert d["old_support"] == any(v[action] == d["reply"] for v in ext)
        if name in ("memory", "off", "reverse", "outside", "post", "base"):
            assert len(d["values"]) == len(pool)
            assert action == next(
                i for i, s in enumerate(d["values"]) if max(d["values"]) - s <= 1e-12
            )
            assert all(d["value_before"] - 1e-10 <= v <= 1 + 1e-10 for v in d["values"])
        info = by_action[action]
        post = compare(d["after"], y)
        if name != "retrieval":
            assert not post[2] or info["possible"]
            assert not info["forced"] or d["after"] == info["best"]
            if name in ("off", "matched"):
                assert d["after"] == info["best"]
        out[name] = {
            "hit": post,
            "prior": compare(d["before"], y),
            "action": action,
            "answer": d["after"],
            "supported": d["old_support"],
            "present": info["present"],
            "pool": info["pool"],
            "consistent": info["consistent"],
            "possible": info["possible"],
            "forced": info["forced"],
            "different": d["after"] != info["best"],
        }
    return out, {
        "raw": raw,
        "retained": len(ext),
        "prior_coverage": initial["present"],
        "probed": len(metrics),
        "any_coverage": any(v["present"] for v in by_action.values()),
        "any_generated": any(v["pool"] for v in by_action.values()),
        "any_possible": any(v["possible"] for v in by_action.values()),
        "disagreement": len({tuple(v[-2:]) for v in ext}) > 1,
        "useful": max(off["values"]) - min(off["values"]) > 1e-10,
        "effect": mem["post"][2],
    }


def delta(a, b):
    assert len(a) == len(b) > 0
    diff = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
    return {
        "gain": diff.count(1),
        "loss": diff.count(-1),
        "net": sum(diff),
        "worst": sum(diff) - max(diff),
    }


def contrast(a, b):
    return {
        "actions": sum(x["action"] != y["action"] for x, y in zip(a, b, strict=True)),
        "answers": sum(x["answer"] != y["answer"] for x, y in zip(a, b, strict=True)),
        "outcomes": [
            delta([x["hit"][i] for x in a], [x["hit"][i] for x in b]) for i in range(3)
        ],
    }


def totals(lst):
    def total(field):
        return [sum(values) for values in zip(*(x[field] for x in lst), strict=True)]

    return {
        "hit": total("hit"),
        "prior": total("prior"),
        "supported": sum(x["supported"] is True for x in lst),
        "possible": sum(x["possible"] for x in lst),
        "present": sum(x["present"] for x in lst),
        "pool": sum(x["pool"] for x in lst),
        "consistent": sum(x["consistent"] for x in lst),
        "forced": sum(x["forced"] for x in lst),
        "different": sum(x["different"] for x in lst),
        "effect": delta([x["hit"][2] for x in lst], [x["prior"][2] for x in lst]),
    }


def score(tag):
    blob = (ROOT / f"q{tag}.json.xz").read_bytes()
    data = (ROOT / "tasks.json").read_bytes()
    d = json.loads(lzma.decompress(blob))
    assert d["tag"] == tag and d["manifest"] == hashlib.sha256(data).hexdigest()
    tasks = json.loads(data)["tasks"]
    assert len(tasks) == len(d["runs"]) == 54
    dirty = []
    clean = []
    coverage = []
    for i, (task, events) in enumerate(zip(tasks, d["runs"], strict=True)):
        rows, bad, good, pool, y = reconstruct(i, task)
        assert len(rows) == len(events["lengths"])
        assert events["replay"] == [digest(t) for t in events["events"]] * 2
        primitive = atoms(rows)
        a, _ = check_event(events["events"][0], rows, bad, pool, y, primitive)
        b, c = check_event(events["events"][1], rows, good, pool, y, primitive)
        dirty.append(a)
        clean.append(b)
        coverage.append(c)

    def column(group, name):
        return [r[name] for r in group]

    def detail(name):
        a, b = column(dirty, name), column(clean, name)
        return {
            "dirty": totals(a),
            "clean": totals(b),
            "repair": contrast(b, a),
            "versus": contrast(column(clean, "memory"), b),
        }

    results = {name: detail(name) for name in METHODS}
    strict = all(
        z["net"] > 0 and z["worst"] > 0
        for m, v in results.items()
        if m != "memory"
        for z in v["versus"]["outcomes"]
    )
    stat = {
        k: sum(e[k] for e in coverage)
        for k in (
            "any_coverage",
            "any_generated",
            "any_possible",
            "disagreement",
            "useful",
            "prior_coverage",
        )
    }
    stat.update(
        median_effect=median(c["effect"] for c in coverage),
        median_search=median(c["raw"] for c in coverage),
        median_width=median(c["retained"] for c in coverage),
        distinct_checks=sum(c["probed"] for c in coverage),
    )
    strata = {}
    for count in (1, 2, 3):
        subset = [
            r
            for r, t in zip(clean, tasks, strict=True)
            if len(t["support"][0][0]) == count
        ]
        strata[count] = {
            "n": len(subset),
            **{m: totals(column(subset, m))["hit"] for m in METHODS},
        }
    return {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "cases": d["manifest"],
        "weights": d["weights"],
        "versions": d["versions"],
        "dim": d["dim"],
        "tokens": sum(sum(v["lengths"]) for v in d["runs"]),
        "metrics": results,
        "coverage": stat,
        "arity": strata,
        "restored": True,
        "passed": strict,
        "direct_digest": digest(column(clean, "off")),
        "memory_digest": digest(column(clean, "memory")),
    }


if __name__ == "__main__":
    res = {t: score(t) for t in ("06", "17")}
    assert res["06"]["direct_digest"] == res["17"]["direct_digest"]
    print(json.dumps(res, sort_keys=True, indent=2, allow_nan=False))
