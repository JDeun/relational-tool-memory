"""DERRICK. Matched binary and square-loss gates on new synthetic tools."""

import json
from types import SimpleNamespace

import torch
from rtm_repair_memodaydory_deckfit import cw, hw, law, r, rd, sp, ts

SEEDS = range(1532101, 1532105)
DIRECT = ("joint", "mlpDirect", "g_mlpDirect")
MAIN = "hit_internal"
FOCUS = (
    MAIN,
    "internal",
    *DIRECT,
    "hit_mlpDirect",
    "hit_raw",
    "hit_rawDiff",
    "hit_emptyTrain",
    "hit_outProduct",
    "hit_frozenWrite",
    "hit_noWrite",
    "hit_removed",
    "hit_reversed",
    "triangle",
)


def choice(s, f, y):
    grid = torch.arange(9, dtype=s.dtype) / 8
    correct = (ts.mix(s[None], f[None], grid[:, None]) > 0) == (y[None] > 0)
    return grid[correct.sum(1).argmax()]


def calibration(net, scenes, empty, estimates, weights):
    rows = []
    for name, v in scenes.items():
        e = cw.evidence(v)
        p = r.prepare(net, v)
        est = estimates[name]
        probs = r.transport(est)
        for history in (e.original, e.measured):
            table = cw.infer(history)[v.tools]
            q, z, _ = sp.predict(net, v, p, empty, probs, est, table, weights)
            s = ts.base(q)
            rows.append((s, ts.group(s, table), cw.target(v.forced, table), z))
    s, zone, y = (torch.cat([row[i] for row in rows]) for i in range(3))
    hit = {}
    for k in rows[0][-1]:
        f = torch.cat([row[-1][k] for row in rows])
        hit[k] = torch.stack(
            [choice(s[m], f[m], y[m]) for m in (zone == j for j in range(4))]
        )
    return ts.calibrate(rows), hit


def endpoint(net, v, prefix, empty, probs, estimate, table, weights, square, hit):
    q, pred, err = ts.endpoint(
        net, v, prefix, empty, probs, estimate, table, weights, square
    )
    s = ts.base(q)
    idx = ts.group(s, table)
    for k, gates in hit.items():
        if k != "triangle":
            raw = pred["full" if k == "internal" else k]
            pred["hit_" + k] = ts.mix(s, raw, gates[idx])
    w = weights[1]["internal"]
    a = hit["internal"][idx]
    pred["triangle"] = ts.mix(s, sp.read(q, w), a)
    err = max(err, cw.c.equal_scores(pred[MAIN], pred["triangle"]))
    skip = {}
    for name, gates in ((MAIN, hit["internal"]), ("internal", square["internal"][1])):
        skip[name], gap = hw.endpoint(net, v, probs.joint, table, w, gates)
        err = max(err, gap)
        mid, _, mask = hw.masks(s, q.xp, gates[idx], w, hw.bound(net, w))
        err = max(
            err, cw.c.equal_scores(pred[name], ts.mix(s, sp.read(q, w), gates[idx]))
        )
        if not torch.equal(mid[mask] > 0, pred[name][mask] > 0):
            raise ArithmeticError("Unsafe skip")
    return q, pred, err, skip


def worst_after_exclusion(delta, tools):
    # Each two consecutive expressions belong to one situation.
    by_situation = delta.reshape(-1, 4).sum(1)
    by_tool = torch.zeros(8, dtype=torch.long).scatter_add_(0, tools, delta.sum(1))
    return int(delta.sum() - by_situation.max()), int(delta.sum() - by_tool.max())


def grade(pred, truth, tools):
    correct = {k: (x > 0) == truth for k, x in pred.items()}
    own = correct[MAIN]
    counts = {}
    failures = []
    for k, hit in correct.items():
        gap = own.long() - hit.long()
        ds, dt = worst_after_exclusion(gap, tools)
        pair = int(hit.all(1).sum())
        if k != MAIN and min(ds, dt, int(gap.sum()), int(own.all(1).sum()) - pair) <= 0:
            failures.append(k)
        counts[k] = [
            int(hit.sum()),
            pair,
            ds,
            dt,
            int((gap > 0).sum()),
            int((gap < 0).sum()),
        ]
    return counts, failures


def panel(net, v, empty, est, weights, square, hit):
    probs, e, prefix = r.transport(est), cw.evidence(v), r.prepare(net, v)
    before, after = [
        endpoint(
            net,
            v,
            prefix,
            empty,
            probs,
            est,
            cw.infer(h)[v.tools],
            weights,
            square,
            hit,
        )
        for h in (e.original, e.measured)
    ]
    changes = ts.replay(
        net, v, prefix, e, probs, weights[1]["internal"], hit["internal"], before, after
    )
    truth = cw.target(v.forced, e.truth[v.tools]) > 0
    if not (
        torch.equal(v.tools[::2], v.tools[1::2])
        and torch.equal(truth[::2], truth[1::2])
    ):
        raise ArithmeticError("Situation mismatch")
    result = {
        "updates": len(changes),
        "scope": sum(x["scope"] for x in changes.values()),
        "changed": sum(x["table"] for x in changes.values()),
        "answerChanges": sum(x["answers"] for x in changes.values()),
        "maxError": max(after[2], before[2]),
    }
    for key, z in (("before", before), ("after", after)):
        counts, failures = grade(z[1], truth, v.tools)
        result[key] = {"counts": counts, "failures": sorted(failures), "skip": z[3]}
    moved = {}
    for k in before[1]:
        a, b = ((z[1][k] > 0) == truth for z in (before, after))
        moved[k] = [int((~a & b).sum()), int((a & ~b).sum())]
    result["correction"] = moved
    if sum(moved[MAIN]) != result["answerChanges"]:
        raise ArithmeticError("Revision replay mismatch")
    return result


def trial(seed):
    cfg, w, _ = cw.fixture(seed)
    net = cw.Dory(cfg, w, cw.recurrent)
    train = law.scene(seed, 0, ordinary=True)
    v0 = next(iter(train.values()))
    empty = r.prepare(net, SimpleNamespace(x=torch.zeros_like(v0.x)))
    estimates, theta, table = ts.train_maps(train, law.evidence(seed, 0))
    batches, y = rd.training(net, train, estimates, empty)
    prefixes = []
    for v in train.values():
        prefixes.extend([r.prepare(net, v)] * 2)
    if not all(
        torch.equal(b.clean, p.clean) for b, p in zip(batches, prefixes, strict=True)
    ):
        raise ArithmeticError("Mismatched training inputs")
    weights, _ = sp.heads(net, prefixes, batches, y)
    other = seed + 10000000
    aux = law.scene(other, 0, ordinary=True)
    est = ts.held(aux, law.evidence(other, 0), theta, table)
    square, hit = calibration(net, aux, empty, est, weights)
    valid = law.scene(seed, 1, ordinary=True)
    est = ts.held(valid, law.evidence(seed, 1), theta, table)
    panels = {
        k: panel(net, v, empty, est[k], weights, square, hit) for k, v in valid.items()
    }
    total = {m: sum(x["after"]["counts"][m][0] for x in panels.values()) for m in FOCUS}
    return {
        "panels": panels,
        "after": total,
        "reproduced": all(total["internal"] > total[k] for k in DIRECT),
        "gates": {
            k: [square[k][1].tolist(), hit[k].tolist()] for k in hit if k != "triangle"
        },
    }


@torch.no_grad()
def report():
    trials = {str(seed): trial(seed) for seed in SEEDS}
    rows = [
        v[t]
        for item in trials.values()
        for v in item["panels"].values()
        for t in ("before", "after")
    ]
    failures = set().union(*(row["failures"] for row in rows))
    return {
        "trials": trials,
        "strict": not failures,
        "withoutTriangle": not failures - {"triangle"},
        "fields": [
            "hits",
            "paired",
            "minDeltaDropSituation",
            "minDeltaDropTool",
            "fixedVsControl",
            "lostVsControl",
        ],
        "correctionFields": ["fixed", "lost"],
        "gateOrder": ["square", "binary"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(report(), sort_keys=True, allow_nan=False, separators=(",", ":")))
