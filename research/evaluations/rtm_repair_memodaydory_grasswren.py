"""GRASSWREN. Validate a proposed memory update on independent disagreements."""

import json
import math

import rtm_repair_memodaydory_mountainstar as h
import torch
from rtm_repair_memodaydory_mountainstar import D, m, s

SEEDS = range(28501001, 28501009)
RHO = 9 / 16
PRICE = 3 / 256
BASE = h.LAWS["usual"]
REVERSE = BASE._replace(c=(1 / 16, 7 / 8, 1 / 16))
WORLDS = {
    "usual": (BASE, 0.0, 1),
    "reverse": (REVERSE, 0.0, 1),
    "erase": (BASE._replace(c=(1 / 16, 1 / 16, 7 / 8)), 0.0, 1),
    "small": (BASE._replace(c=(3 / 8, 3 / 8, 1 / 4)), 0.0, 1),
    "tilt": (REVERSE, 0.8, 1),
    "meaning": (REVERSE, 0.0, -1),
}
METHODS = ("always", "evidence", "stop", "end", "majority")


def likelihood(d, p):
    z = h.project(d.x, p.axes)
    return h.components(h.hidden(z, d.o), torch.zeros_like(d.o))[0]


def estimate(den, prior):
    w = prior
    for _ in range(12):
        joint = w * den
        w = (joint / joint.sum(-1, keepdim=True)).mean(0)
    return w


def adapt(d, p):
    den = likelihood(d, p)
    prior = m.probs(p.law)
    half = estimate(den[:1024], prior)
    valid = den[1024:]
    ratio = float(((valid @ half).log() - (valid @ prior).log()).sum())
    full = estimate(den, prior)
    return p._replace(law=p.law._replace(c=tuple(full.tolist()))), ratio


def compare(d, p, new):
    z = h.project(d.x, p.axes)
    comp = h.components(h.hidden(z, d.o), m.route(d, p.law))
    counts = (d.n > 0).sum(1)

    def run(model):
        mass = m.initial(model.law)[0][counts].sum(-1)
        w = mass / mass.sum(-1, keepdim=True)
        prob = m.marginal(comp, w)
        err = max(
            h.agree(prob, h.direct(d, model, w)),
            h.agree(prob, h.expanded(z, d.o, m.route(d, p.law), w)),
        )
        return prob, err

    left, e = run(p)
    right, f = run(new)
    return left, right, max(e, f)


def instrument(seed, t, polarity):
    def ask(idx):
        assert len(torch.unique(idx)) == len(idx)
        g = torch.Generator().manual_seed(seed)
        draw = torch.rand(len(idx), generator=g, dtype=D)
        return m.sign(draw, RHO * polarity * (2 * t.y[idx] - 1))

    return ask


def check(left, right, ask):
    idx = torch.where((left > 0.5) != (right > 0.5))[0]
    vote = (2 * (right[idx] > 0.5).long() - 1) * ask(idx)
    # The early policy depends only on the prefix. Remaining visits belong
    # to the fixed-sample controls and are charged to them separately.
    den = plus = 1
    stop = None
    for j, v in enumerate(vote.tolist(), 1):
        plus *= 5 if v > 0 else 3
        den *= 4
        if stop is None and plus >= 20 * den:
            stop = j
    return {
        "changed": len(idx),
        "early": stop if stop is not None else len(idx),
        "stop": stop is not None,
        "end": plus >= 20 * den,
        "majority": bool(vote.sum() > 0),
        "estimated_gain": float(vote.sum()) / (len(left) * RHO),
    }


def row(seed, axes, p, law, tilt, polarity):
    support = h.trial(seed, 1024, axes, law, tilt)[0]
    new, ratio = adapt(support, p)
    validation, _, t = h.trial(seed + 100, 1024, axes, law, tilt)
    first, second, err = compare(validation, p, new)
    audit = check(first, second, instrument(seed + 200, t, polarity))
    use = {
        "always": True,
        "evidence": ratio >= math.log(200),
        **{k: audit[k] for k in ("stop", "end", "majority")},
    }
    visits = {
        "always": 0,
        "evidence": 0,
        "stop": audit["early"],
        "end": audit["changed"],
        "majority": audit["changed"],
    }
    test, _, truth = h.trial(seed + 300, 1024, axes, law, tilt)
    old, updated, e = compare(test, p, new)
    y = (truth.y if polarity > 0 else 1 - truth.y).view(-1, 2)
    out = {}
    for k, action in use.items():
        pred = updated if action else old
        grade = s.grade(
            {"new": pred.view(-1, 2), "fixed": old.view(-1, 2)},
            {},
            y,
            max(e, err),
            "new",
        )
        out[k] = {**grade, "active": int(action), "visits": visits[k]}
    return {"ratio": ratio, "prior": new.law.c, "audit": audit, "arms": out}


def wiring(seed):
    axes, _, p = h.prepare(seed)
    return {
        "seed": seed,
        "rows": {
            k: row(seed + 10000 + 1000 * j, axes, p, *v)
            for j, (k, v) in enumerate(WORLDS.items())
        },
    }


def score(rows):
    first = [z["arms"] for z in rows]
    result = {}
    for k in METHODS:
        parts = [z[k] for z in first]
        item = s.summary(parts, "new")
        visits = sum(v["visits"] for v in parts)
        active = sum(v["active"] for v in parts)
        margin = item["arms"]["fixed"]["single"]["delta"]
        lost = sum(
            v["arms"]["new"]["correct"] < v["arms"]["fixed"]["correct"] for v in parts
        )
        result[k] = {
            **item,
            "active": active,
            "visits": visits,
            "net": margin - PRICE * visits,
            "losses": lost,
            "gain": s.robust(item, "fixed"),
        }
    return {
        "methods": result,
        "estimate": sum(v["audit"]["estimated_gain"] for v in rows) / len(rows),
    }


def study(seeds=SEEDS):
    wires = [wiring(seed) for seed in seeds]
    test = {k: score([z["rows"][k] for z in wires]) for k in WORLDS}
    passes = {
        k: all(
            test[name]["methods"][k]["gain"] and test[name]["methods"][k]["net"] > 0
            for name in ("reverse", "erase")
        )
        and not test["meaning"]["methods"][k]["active"]
        for k in METHODS
    }
    return {"wires": wires, "test": test, "passes": passes}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
