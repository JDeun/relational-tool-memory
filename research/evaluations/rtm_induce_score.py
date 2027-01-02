"""Independent search trace replay. Never imported from the policy code."""

import hashlib
import json
import lzma
import math
from collections import Counter
from functools import cache
from pathlib import Path
from statistics import median

from rtm_induce_ceiling import analyze
from rtm_induce_lang import enumerate_all, extend, program
from rtm_induce_tasks import PROBES, SEEDS, cases
from rtm_induce_vote import choose, predict, weights

ROOT = Path("research/results/rtm-induce-503")
MODES = (
    "memory",
    "reset",
    "shuffle",
    "solo",
    "static",
    "direct",
    "late",
    "external",
    "no_check",
    "matched",
    "fixed",
)
CONTROLS = (
    "reset",
    "shuffle",
    "solo",
    "static",
    "direct",
    "late",
    "no_check",
    "matched",
)


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def truth(pair, gold):
    return [int(a == b) for a, b in zip(pair, gold, strict=True)] + [int(pair == gold)]


def replay(values, history, gold, event, mode, limits):
    target = gold[-2:]
    assert len(event["cuts"]) == 5
    attempts = [tuple(c) for c in event["attempts"]]
    seen = {(): values(())}
    used = set()
    shortest = {values(()): ()}
    cursor = 0
    first = 0 if values(())[-2:] == target else None
    exact = 0 if values(()) == gold else None
    for j, (stop, level, budget) in enumerate(
        zip(event["cuts"], (1, 2, 3, 2, 3), (12, 12, 12, 18, 30), strict=True)
    ):
        available = sum(len(c) == level - 1 for c in seen) * 12
        already = sum(1 for c in attempts[:cursor] if len(c) == level)
        assert stop == cursor + min(
            budget, available - already
        ) and cursor <= stop <= len(attempts)
        for step in range(cursor, stop):
            code = attempts[step]
            assert len(code) == level and code[:-1] in seen and 0 <= code[-1] < 12
            edge = (seen[code[:-1]], code[-1])
            assert edge not in used
            used.add(edge)
            s = values(code)
            if first is None and s[-2:] == target:
                first = step + 1
            if exact is None and s == gold:
                exact = step + 1
            previous = shortest.get(s)
            if previous is None or len(previous) > level:
                if previous is not None:
                    del seen[previous]
                shortest[s] = code
                seen[code] = s
        cursor = stop
        if j == 2:
            pool = list(seen.values())
            base = weights(pool, history)
            prior = predict(pool, base)
            assert prior == tuple(map(tuple, event["before"]))
            action = None
            extra = None
            if mode != "no_check":
                action, reply = event["check"]
                assert (
                    type(action) is int
                    and action in PROBES
                    and tuple(reply) == gold[action]
                )
                if mode not in ("matched", "fixed"):
                    assert action == choose(pool, base, PROBES)
                extra = (action, tuple(reply))
            else:
                assert event["check"] is None
    assert len(attempts) == cursor and cursor <= 84
    bank = list(seen.values())
    w = weights(bank, history, extra)
    if mode == "late":
        assert len(w) == len(event["adjust"]) and all(
            math.isfinite(k) for k in event["adjust"]
        )
        w = [m * math.exp(k) for m, k in zip(w, event["adjust"], strict=True)]
    else:
        assert event["adjust"] == []
    ans = predict(bank, w)
    assert ans == tuple(map(tuple, event["after"]))
    assert (first is not None) == any(s[-2:] == target for s in bank)
    assert (exact is not None) == (gold in bank)
    assert first is not None or ans != target
    return {
        "prior": truth(prior, target),
        "hit": truth(ans, target),
        "action": action,
        "ans": ans,
        "covered": int(first is not None),
        "full": int(exact is not None),
        "first": first,
        "at_probe": int(first is not None and first <= event["cuts"][2]),
        "calls": cursor,
        "retained": len(bank),
        "identifies": int(action in limits["guaranteed"]),
        "residual_one": int(action is not None and limits["residual"][action - 3] == 1),
    }


def audit(w, log):
    gold = tuple(program(w.code, row) for row in w.rows)
    assert w.clean == gold[:3] and len(set(w.rows)) == 10
    assert sum(a != b for a, b in zip(w.dirty, w.clean, strict=True)) == 1

    @cache
    def values(code):
        if not code:
            return tuple(x for x, _ in w.rows)
        return extend(code[-1], values(code[:-1]), w.rows)

    signatures = enumerate_all(w.rows)
    bounds = analyze(signatures, w.clean, PROBES, gold[-2:], gold[3:8])
    bounds["universe"] = len(signatures)
    bounds["group"] = (
        "prior"
        if bounds["pairs"] == 1
        else ("separable" if bounds["guaranteed"] else "unresolved")
    )
    assert log["replay"] == [digest(event["memory"]) for event in log["events"]] * 2
    records = []
    for hist, d in zip((w.dirty, w.clean), log["events"], strict=True):
        assert set(d) == set(MODES)
        assert d["external"] == d["memory"]
        assert d["fixed"]["check"] == d["solo"]["check"]
        assert d["matched"]["check"] == d["memory"]["check"]
        assert d["direct"]["attempts"] == d["late"]["attempts"]
        for k in ("fixed", "no_check"):
            assert (
                d[k]["attempts"][: d[k]["cuts"][2]]
                == d["memory"]["attempts"][: d["memory"]["cuts"][2]]
            )
        assert (
            d["matched"]["attempts"][: d["matched"]["cuts"][2]]
            == d["solo"]["attempts"][: d["solo"]["cuts"][2]]
        )
        records.append({k: replay(values, hist, gold, d[k], k, bounds) for k in MODES})
    values.cache_clear()
    return bounds, records


def delta(a, b):
    pairs = list(zip(a, b, strict=True))
    assert pairs
    v = [x - y for x, y in pairs]
    return {
        "gain": v.count(1),
        "loss": v.count(-1),
        "net": sum(v),
        "worst": sum(v) - max(v),
    }


def contrast(a, b):
    def compare(k):
        return delta([i[k] for i in a], [i[k] for i in b])

    return {
        "actions": sum(x["action"] != y["action"] for x, y in zip(a, b, strict=True)),
        "answers": sum(x["ans"] != y["ans"] for x, y in zip(a, b, strict=True)),
        "hit": [
            delta([x["hit"][j] for x in a], [y["hit"][j] for y in b]) for j in range(3)
        ],
        "covered": compare("covered"),
        "full": compare("full"),
    }


def summarize(rows):
    first = [x["first"] for x in rows if x["first"] is not None]
    total = {
        k: sum(r[k] for r in rows)
        for k in ("covered", "full", "at_probe", "identifies", "residual_one")
    }
    for k in ("hit", "prior"):
        total[k] = [sum(c) for c in zip(*(r[k] for r in rows), strict=True)]
    total["after_growth"] = delta(
        [r["hit"][2] for r in rows], [r["prior"][2] for r in rows]
    )
    total.update(
        median_first=median(first) if first else None,
        median_retained=median(r["retained"] for r in rows),
        calls=dict(Counter(r["calls"] for r in rows)),
    )
    return total


def score(i):
    blob = (ROOT / ("first.json.xz", "second.json.xz")[i]).read_bytes()
    data = json.loads(lzma.decompress(blob))
    assert SEEDS[i] == data["seed"]
    assert len(data["runs"]) == 192 and len(data["train"]["trace"]) == 256
    rows = [audit(world, x) for world, x in zip(cases(i), data["runs"], strict=True)]
    bounds = [b for b, _ in rows]
    state = [{k: [v[j][k] for _, v in rows] for k in MODES} for j in (0, 1)]
    dirty, clean = state
    metrics = {}
    for k in MODES:
        metrics[k] = {
            "clean": summarize(clean[k]),
            "dirty": summarize(dirty[k]),
            "repair": contrast(clean[k], dirty[k]),
            "comparison": contrast(clean["memory"], clean[k]),
        }

    def cells(group):
        return {
            k: [x for x, b in zip(clean[k], bounds, strict=True) if b["group"] == group]
            for k in MODES
        }

    groups = {}
    for group in ("prior", "separable", "unresolved"):
        sub = cells(group)
        if sub["memory"]:
            groups[group] = {
                "count": len(sub["memory"]),
                "by": {k: summarize(v) for k, v in sub.items()},
            }
    matched = contrast(clean["fixed"], clean["solo"])
    after = contrast(clean["memory"], clean["matched"])
    assert after == metrics["matched"]["comparison"]
    pair_effects = {
        k: {
            "fixed-solo": contrast(v["fixed"], v["solo"]),
            "matched-solo": contrast(v["matched"], v["solo"]),
            "memory-fixed": contrast(v["memory"], v["fixed"]),
            "memory-matched": contrast(v["memory"], v["matched"]),
            "memory-no_check": contrast(v["memory"], v["no_check"]),
        }
        for k, v in zip(("dirty", "clean"), state, strict=True)
    }
    strict = all(
        r["net"] > 0 and r["worst"] > 0
        for k in CONTROLS
        for r in metrics[k]["comparison"]["hit"]
    )
    fixed_pass = all(r["net"] > 0 and r["worst"] > 0 for r in matched["hit"])
    forecast = all(
        metrics[k]["comparison"][m]["net"] > 0
        for k in ("static", "solo")
        for m in ("covered",)
    ) and all(metrics[k]["comparison"]["hit"][2]["net"] > 0 for k in ("static", "solo"))
    return {
        "seed": data["seed"],
        "versions": data["versions"],
        "training": data["train"]["digest"],
        "sha256": hashlib.sha256(blob).hexdigest(),
        "metrics": metrics,
        "match": pair_effects,
        "groups": groups,
        "bounds": {
            "median_universe": median(b["universe"] for b in bounds),
            "median_consistent": median(b["count"] for b in bounds),
            "prior": sum(b["before"] for b in bounds),
            "after": sum(b["after"] for b in bounds),
            "pairs": median(b["pairs"] for b in bounds),
        },
        "decision": {
            "forecast": forecast,
            "strict": strict,
            "fixed": fixed_pass,
            "restored": True,
            "pass": strict and fixed_pass,
        },
    }


if __name__ == "__main__":
    out = [score(i) for i in range(2)]
    assert out[0]["training"] != out[1]["training"]
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
