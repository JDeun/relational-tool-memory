"""STANCHION. Limit each score to the range compatible with two soft marginals."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_waterway as w
import torch
from rtm_repair_memodaydory_strake import SEEDS
from rtm_repair_memodaydory_waterway import cache, cw, ff, fit, j, law, require, sp, ts


def interval(mass, tables):
    p = mass[:, 2] + mass[:, 3]
    q = mass[:, 1] + mass[:, 3]
    lo = (p + q - 1).clamp_min(0)
    hi = torch.minimum(p, q)
    require(
        ((mass[:, 3] >= lo - 1e-12) & (mass[:, 3] <= hi + 1e-12)).all(), "Invalid joint"
    )

    def endpoint(t):
        m = torch.stack((1 - p - q + t, q - t, p - t, t), dim=1)
        return j.direct(m, tables)

    a, b = endpoint(lo), endpoint(hi)
    return torch.minimum(a, b), torch.maximum(a, b)


def limit(z, low, high):
    return torch.minimum(torch.maximum(z, low), high)


def early(net, c, cue, mass, table, low, high, ref):
    # 'answer' contains binary decisions only. Never read the reference to route.
    answer = low > 0
    fixed = answer | (high <= 0)
    i, k = (~fixed).nonzero(as_tuple=True)
    gap = 0.0
    if len(i):
        rows, which = torch.unique_consecutive(i, return_inverse=True)
        st = ff.stream(net, cue[rows])
        active = cache.Cache(*(x[which] for x in st))
        weight = c["compact"]
        x = sp.slot(cw.memory(mass[i], table[i, k, None])[:, 0], weight)
        h = cache.finish(net, active, x)
        s = j.direct(mass[i], table[i, k, None])
        a = c["compactAlpha"][ts.group(s, table[i, k, None])][:, 0]
        pred = ts.mix(s[:, 0], sp.value(x, h - x, weight), a)
        answer[i, k] = limit(pred, low[i, k], high[i, k]) > 0
        gap = float((pred - ref[i, k]).abs().max())
    require(
        gap <= 1e-9 and torch.equal(answer, limit(ref, low, high) > 0),
        "Early read changed answer",
    )
    return {
        "fixed": int(fixed.sum()),
        "both": int(fixed.all(1).sum()),
        "read": len(i),
        "maxError": gap,
    }


def endpoint(net, c, v, cue, mass, t):
    scores, err = w.score(net, c, v.x, cue, mass, t)
    low, high = interval(mass, t)
    check = early(net, c, cue, mass, t, low, high, scores["compact"])
    require(err <= 1e-9, "Dense reference")
    adjusted = {k: limit(z, low, high) for k, z in scores.items()}
    cw.c.equal_scores(adjusted["direct"], scores["direct"])
    require(
        torch.equal(adjusted["exact"] > 0, adjusted["compact"] > 0),
        "Wrong exact decision",
    )
    return {**adjusted, **{"base_" + k: z for k, z in scores.items()}}, check


def panel(net, c, v, hist, e):
    cue, mass = fit.held(v.x, v.tools, hist, c)
    left, right = (
        endpoint(net, c, v, cue, mass, t[v.tools])[0] for t in w.pending(e.original)
    )
    old = {k: w.resolve(left[k], right[k]) for k in left}
    t = cw.infer(e.measured)[v.tools]
    scores, check = endpoint(net, c, v, cue, mass, t)
    new = {k: w.sign(z) for k, z in scores.items()}
    require(torch.equal(t, e.truth[v.tools]), "Wrong confirmed table")
    truth = cw.target(v.forced, e.truth[v.tools])
    before = w.grade(old, truth, v.tools)
    after = w.grade(new, truth, v.tools)
    change = {k: w.changes(old[k], new[k], truth) for k in old}
    seg = w.segments(v, t, truth, old, new)
    by_table = {}
    for name, tab in w.CLASSES.items():
        mask = (t == t.new_tensor(tab) * 2 - 1).all(-1)
        p = new["compact"] == truth
        q = new["base_compact"] == truth
        by_table[name] = [int((mask & p & ~q).sum()), int((mask & q & ~p).sum())]
    return {
        "before": before,
        "after": after,
        "change": change,
        "skip": check,
        "byTable": by_table,
        "segments": {k: seg[k] for k in w.CLASSES},
    }


def trial(seed, c):
    net = fit.network(seed)
    valid = law.scene(seed, 1, ordinary=True)
    e = fit.source(seed, 1)
    hist = law.evidence(seed, 1)
    return {k: panel(net, c, v, hist[k], e) for k, v in valid.items()}


@torch.no_grad()
def report(path):
    packed = json.loads(Path(path).read_bytes())
    require(set(map(int, packed)) == set(SEEDS), "Training split mismatch")
    trials = {s: trial(s, fit.load(packed[str(s)])) for s in SEEDS}
    failed = {
        m
        for ps in trials.values()
        for row in ps.values()
        for m in row["after"]["failed"]
    }
    return {
        "trials": trials,
        "strict": not failed,
        "withoutExact": not failed - {"exact"},
        "counts": [
            "hits",
            "paired",
            "pending",
            "minDropSituation",
            "minDropTool",
            "fixedVsControl",
            "lostVsControl",
        ],
        "change": ["wrongToRight", "pendingToRight", "rightToWrong", "pendingToWrong"],
        "tableEffect": ["fixed", "lost"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(
        json.dumps(
            report(sys.argv[1]), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    )
