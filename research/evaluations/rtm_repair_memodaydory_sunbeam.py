"""SUNBEAM. Stop acquiring support devices once a prior change is decided."""

import json
import math

import rtm_repair_memodaydory_bristlebill as h
import torch
from rtm_repair_memodaydory_bristlebill import e, g, m, s

SEEDS = range(27301001, 27301009)
LIMIT = math.log(200)


def sequential(like, start, train=256):
    fit = like[:train]
    proposal = h.refit(fit, start)
    current = 0.0
    base = start.tolist()
    new = proposal.tolist()
    for n, row in enumerate(like[train:], train + 1):
        a, b, c = row.tolist()
        current += math.log(
            (a * new[0] + b * new[1] + c * new[2])
            / (a * base[0] + b * base[1] + c * base[2])
        )
        if current >= LIMIT:
            return h.refit(like[:n], start), n, "accept"
        if current <= -LIMIT:
            return start, n, "reject"
    return start, len(like), "undecided"


def calibrate(d, p):
    # A simulated stream, with the same independent likelihood rows for both designs.
    like, _ = m.components(d._replace(t=torch.zeros_like(d.t)), p)
    start = m.probs(p.law)
    fast, n, state = sequential(like, start)
    _, ratio = h.evidence(*like.chunk(2), start)
    use = ratio >= LIMIT
    full = h.refit(like, start) if use else start

    def param(w):
        return m.Params(p.axis, p.law._replace(c=tuple(w.tolist())))

    return {"fixed": p, "stream": param(fast), "full": param(full)}, {
        "devices": n,
        "state": state,
        "full": int(use),
    }


def evaluate(net, d, log, t, comp, p):
    prob, _, error = m.verify(d, p, log, comp)
    info = g.create(d, log, t, p)
    warm = net.predict(info)[0]
    error = max(error, e.agree(warm, net.predict(info, "expanded")[0]))
    return {"warm": warm.view(-1, 2), "direct": prob.view(-1, 2)}, error


def wiring(seed):
    axis, plain, p = g.prepare(seed, 1.6)
    d, rec, t, _ = g.episode(seed + 3000, 96 * 128, axis, p, m.Law(strength=1.6))
    net = e.fit(p, plain, g.create(d, rec, t, p), "warm")
    rows = {}
    with torch.no_grad():
        for j, (name, law) in enumerate(h.LAWS.items()):
            law = law._replace(strength=1.6)
            priors, trace = calibrate(
                m.trial(seed + 30000 + 1000 * j, 1024, axis, law)[0], p
            )
            args = g.episode(seed + 20000 + 1000 * j, 1024, axis, p, law)
            runs = {k: evaluate(net, *args, v) for k, v in priors.items()}
            row = {"trace": trace}
            for arm in ("direct", "warm"):
                pred = {k: a[arm] for k, (a, _) in runs.items()}
                row[arm] = s.grade(
                    pred,
                    {},
                    args[2].y.view(-1, 2),
                    max(z[1] for z in runs.values()),
                    "stream",
                )
            rows[name] = row
    return {"seed": seed, "rows": rows}


def summarize(rows):
    cost = sum(r["trace"]["devices"] for r in rows) / len(rows)
    counts = {
        k: sum(r["trace"]["state"] == k for r in rows)
        for k in ("accept", "reject", "undecided")
    }
    out = {
        "devices": cost,
        "terminal": counts,
        "fixed_accept": sum(r["trace"]["full"] for r in rows),
    }
    ok = cost <= 1024
    for arm in ("warm", "direct"):
        stat = s.summary([r[arm] for r in rows], "stream")
        out[arm] = stat
        ok = (
            ok
            and s.robust(stat, "fixed")
            and stat["arms"]["full"]["single"]["delta"] >= -0.0025 * stat["n"]
        )
    return {**out, "passed": ok}


def study(seeds=SEEDS):
    wires = [wiring(i) for i in seeds]
    test = {k: summarize([w["rows"][k] for w in wires]) for k in h.LAWS}
    return {
        "wires": wires,
        "test": test,
        "passes": test["reverse"]["passed"] and test["erase"]["passed"],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
