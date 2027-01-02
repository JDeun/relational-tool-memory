"""Post-hoc expression ceiling and matched-query comparisons, not a prediction path."""

import hashlib
import json
import lzma
from collections import Counter
from functools import cache

from rtm_string_closure import minimum
from rtm_string_search import atoms, enumerate_rules
from rtm_string_verify import ROOT, cap, compare, delta, reconstruct

MODES = ("memory", "off", "matched", "fixed_query", "no_write")
PAIRS = (
    ("memory", "off"),
    ("memory", "matched"),
    ("fixed_query", "off"),
    ("memory", "fixed_query"),
    ("matched", "off"),
    ("memory", "no_write"),
    ("matched", "fresh"),
    ("memory", "fresh"),
)


def level(value):
    return 5 if value is None else value


def ceiling(task, answers, index):
    inputs, _bad, good, pool, targets = reconstruct(index, task)
    n = len(good)
    library = atoms(inputs)

    @cache
    def depth(first, last):
        pairs = []
        if first:
            pairs.extend(enumerate(good))
        if last >= 0:
            pairs.append((n + last, pool[last]))
        pairs.extend([(len(inputs) - 2, targets[0]), (len(inputs) - 1, targets[1])])
        indices = [i for i, _ in pairs]
        parts = {tuple(v[i] for i in indices) for v in library}
        return level(minimum(sorted(parts), tuple(y for _, y in pairs), limit=4))

    limits = [depth(False, -1), depth(True, -1)]
    assert limits[0] <= limits[1]
    outcomes = []
    for step, event in enumerate(answers["events"]):
        dec = event["decisions"]
        action = dec["memory"]["action"]
        extra = (n + action, pool[action])
        assert extra[1] == dec["memory"]["reply"]
        rows, scores, _ = enumerate_rules(inputs, (), library, extra)
        latest = cap([v[-2:] for v in rows], scores, targets)["best"]
        checks = {m: compare(dec[m]["after"], targets) for m in MODES}
        checks["fresh"] = compare(latest, targets)
        if step == 1:
            limits.extend([depth(False, action), depth(True, action)])
            assert limits[0] <= limits[2] <= limits[3] and limits[1] <= limits[3]
            assert limits[2] <= 2 or not checks["memory"][2]
            assert limits[2] <= 2 or not checks["fresh"][2]
            assert limits[0] <= 2 or not any(v[2] for v in checks.values())
        outcomes.append(checks)
    return limits, outcomes


def summary(tag, tasks):
    raw = (ROOT / f"q{tag}.json.xz").read_bytes()
    d = json.loads(lzma.decompress(raw))
    trials = [
        ceiling(t, a, i) for i, (t, a) in enumerate(zip(tasks, d["runs"], strict=True))
    ]
    bounds = {}
    for name, levels in zip(
        ("targets", "targets_support", "targets_probe", "all"),
        zip(*(v[0] for v in trials), strict=True),
        strict=True,
    ):
        bounds[name] = {
            "counts": dict(Counter(levels)),
            "two": sum(x <= 2 for x in levels),
            "four": sum(x <= 4 for x in levels),
        }

    def score(step):
        obs = {m: [entry[step][m] for _, entry in trials] for m in (*MODES, "fresh")}
        hits = {
            m: [sum(c) for c in zip(*group, strict=True)] for m, group in obs.items()
        }
        contrasts = {
            f"{left}-{right}": delta(
                [v[2] for v in obs[left]], [v[2] for v in obs[right]]
            )
            for left, right in PAIRS
        }
        return {"hits": hits, "contrasts": contrasts}

    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bounds": bounds,
        "clean": score(1),
        "dirty": score(0),
    }


if __name__ == "__main__":
    tasks = json.loads((ROOT / "tasks.json").read_bytes())["tasks"]
    d = {tag: summary(tag, tasks) for tag in ("06", "17")}
    for name in ("targets", "targets_support"):
        assert d["06"]["bounds"][name] == d["17"]["bounds"][name]
    print(json.dumps(d, sort_keys=True, indent=2, allow_nan=False))
