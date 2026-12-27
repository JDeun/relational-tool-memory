"""PARULA. Estimate both channels and redraws with two forced repeats."""

import json
import math

import rtm_repair_memodaydory_honeycreeper as h
import torch
from rtm_repair_memodaydory_honeycreeper import b

SEEDS = range(24101001, 24101025)
N = 4096
M = 24576 // 5


def clip(x):
    return min(1.0, max(0.0, float(x)))


def corr(x):
    return math.sqrt(min(0.99, max(0.01, float(x))))


def channel(x):
    return corr(-3 * (x * x.roll(1, 1)).mean())


def solve(old, m, l):
    y = old * m
    now = corr(((math.sqrt(y * y + 24 * max(l, 0.0)) - y) / 4) ** 2)
    return b.Params(old, now, clip(1 - m / (old * now)))


def repeat(obs, ask):
    x = obs.old.prod(-1)
    # No use of the current passive reports.
    j = (x != -x.sum(1, keepdim=True)).long().argmin(1)
    at = x[torch.arange(len(j)), j]
    u = ask(j, torch.zeros_like(j)).prod(-1)
    v = ask(j, torch.ones_like(j)).prod(-1)

    def fit(a):
        return solve(
            channel(x), float((at * (u + a) / 2).mean()), float((u * a).mean())
        )

    return fit(v), fit(u)


def triple(obs):
    x, y = (a.prod(-1) for a in obs)
    r, t = channel(x), channel(y)
    return b.Params(r, t, clip(1 - 1.5 * (x * y).mean() / (r * t)))


def wiring(seed):
    rows = {}
    for i, (name, law) in enumerate(b.LAWS.items()):
        off = seed + 10000 * (i + 1)
        obs, ask, _ = b.world(off, M, law)
        a, c = repeat(obs, ask)
        forced = triple(b.world(off + 1000, N, law, True))
        passive = h.estimate(b.world(off + 2000, N, law)[0], b.Params(0.0, 0.0, 0.0))[1]
        test = b.world(off + 3000, N, law)
        params = {"repeat": a, "duplicate": c, "triple": forced, "passive": passive}
        truth = b.parameters(law)
        reports = {}
        for k, p in params.items():
            row = h.run_policy(*test, p, False)
            reports[k] = {
                "est": p._asdict(),
                "mae": {
                    f: abs(getattr(p, f) - getattr(truth, f)) for f in b.Params._fields
                },
                **{n: row[n] for n in ("net", "checks", "hits", "n", "max_error")},
            }
        rows[name] = reports
    return {"seed": seed, "rows": rows}


def summary(rows):
    stats = b.total(rows)
    for a in stats.values():
        for k in ("est", "mae"):
            a[k] = {name: v / len(rows) for name, v in a[k].items()}

    def margin(g):
        return {
            "delta": sum(g),
            "leave": sum(g) - max(g),
            "wins": sum(v > 0 for v in g),
        }

    change = {}
    for k in ("triple", "passive", "duplicate"):
        change[k] = {
            "error": margin(
                [r[k]["mae"]["redraw"] - r["repeat"]["mae"]["redraw"] for r in rows]
            ),
            "net": margin([r["repeat"]["net"] - r[k]["net"] for r in rows]),
        }
    return {
        "arms": stats,
        "vs": change,
        "passes": {
            m: all(change[k][m]["leave"] > 0 for k in ("triple", "passive"))
            for m in ("error", "net")
        },
    }


def study(seeds=SEEDS):
    wires = [wiring(i) for i in seeds]
    return {
        "wires": wires,
        "events": {
            "repeat": 5 * M,
            "triple": 6 * N,
            "passive": 6 * N,
            "duplicate": 4 * M,
        },
        "test": {k: summary([r["rows"][k] for r in wires]) for k in b.LAWS},
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
