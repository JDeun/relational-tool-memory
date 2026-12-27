"""BLACKBIRD. An order may change how many votes are required, never the threshold."""

import json

import rtm_repair_memodaydory_honeyguide as v
import torch
from rtm_repair_memodaydory_honeyguide import g, h, m, s

SEEDS = range(30701001, 30701009)
REV = g.BASE._replace(c=(3 / 32, 13 / 16, 3 / 32))
WORLDS = {
    **g.WORLDS,
    "reverse": (REV, 0.0, 1),
    "erase": (g.BASE._replace(c=(3 / 32, 3 / 32, 13 / 16)), 0.0, 1),
    "meaning": (REV, 0.0, -1),
    "tilt": (REV, 0.7, 1),
}
MODES = ("pivot", "natural", "high", "low", "wrong")


def order(scores, mode):
    if mode == "natural":
        return list(range(len(scores)))
    return sorted(
        range(len(scores)), key=scores.__getitem__, reverse=mode in ("high", "pivot")
    )


def decide(scores, k, mode, read):
    items = order(scores, mode)
    n = len(items)
    lo, hi = k - 1, k
    used = 0
    left = k
    last = True
    while 0 < left <= n - used:
        if mode in ("pivot", "wrong"):
            pos = lo if last else hi
            if pos == lo:
                lo -= 1
            else:
                hi += 1
        else:
            pos = used
        last = read(items[pos])
        left -= last
        used += 1
    return left == 0, used


def validate(scores, k, votes):
    result = {}
    for mode in MODES:
        seen = set()

        def read(i, seen=seen):
            assert i not in seen
            seen.add(i)
            return votes[i]

        result[mode] = decide(scores, k, mode, read)
        assert len(seen) == result[mode][1]
    full = sum(votes) >= k
    assert all(pair[0] == full for pair in result.values())
    return full, {k: pair[1] for k, pair in result.items()}


def audit(left, right, ask):
    idx = torch.where((left > 0.5) != (right > 0.5))[0]
    scores = (right[idx] - 0.5).abs().tolist()
    votes = ((ask(idx) > 0) == (right[idx] > 0.5)).tolist()
    k = v.cutoff(len(idx))
    active, reads = validate(scores, k, votes)
    return active, {"n": len(idx), "cutoff": k, "active": int(active), "reads": reads}


def episode(seed, axes, p, law, tilt, polarity):
    support = h.trial(seed, 1024, axes, law, tilt)[0]
    updated, _ = g.adapt(support, p)
    d, _, t = h.trial(seed + 100, 4096, axes, law, tilt)
    x, z, e = g.compare(d, p, updated)
    take, events = audit(x, z, g.instrument(seed + 200, t, polarity))
    test, _, truth = h.trial(seed + 300, 1024, axes, law, tilt)
    first, second, e2 = g.compare(test, p, updated)
    out = {"fixed": first, "always": second, "accepted": second if take else first}
    y = truth.y if polarity > 0 else 1 - truth.y
    return {
        **s.grade(
            {k: val.view(-1, 2) for k, val in out.items()},
            {},
            y.view(-1, 2),
            max(e, e2),
            "accepted",
        ),
        "votes": events,
    }


def wiring(seed):
    axes, _, p = h.prepare(seed)
    rows = {
        k: episode(seed + 10000 + 1000 * j, axes, p, *args)
        for j, (k, args) in enumerate(WORLDS.items())
    }
    return {"seed": seed, "rows": rows}


def summarize(rows):
    a = s.summary(rows, "accepted")
    votes = [v["votes"] for v in rows]
    counts = m.b.total(votes)
    perf = {}
    for k in MODES:
        diff = [r["reads"][k] - r["reads"]["pivot"] for r in votes]
        cost = counts["reads"][k] * g.PRICE
        perf[k] = {
            "extra": sum(diff),
            "leave": sum(diff) - max(diff),
            "price": cost,
            "margin": a["arms"]["fixed"]["single"]["delta"] - cost,
        }
    return {**a, "usage": counts, "perf": perf}


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {k: summarize([w["rows"][k] for w in wires]) for k in WORLDS}
    return {
        "wires": wires,
        "test": test,
        "passes": all(
            test[k]["perf"]["natural"]["leave"] > 0 for k in ("reverse", "erase")
        ),
        "preserved": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
