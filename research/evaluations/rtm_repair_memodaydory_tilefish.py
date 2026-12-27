"""TILEFISH. Learn a relationship-only query from adjacent residual inputs."""

import json
from collections import Counter

import rtm_repair_memodaydory_needlefish as f
import torch

D, o = f.D, f.o
SITES = ("0", "2", "4")
BANK = (*SITES, "input", "output")
STEPS = (24, 48, 96)


def new_rule(seed):
    a, b = f.rule(seed)
    return a, 1.5 * b


def live(stack, cache, x, last):
    prev = x * 0 if last is None else last["input"]
    saved, taps, features = f.ticket(stack, cache, x, prev)
    current = {k: taps[k + "_0"].h for k in SITES}
    current.update(input=x, output=features["output"])
    for key, v in current.items():
        features[key] = torch.cat((v, v * 0 if last is None else last[key]), 1)
    return saved, taps, features, current


def data(stack, rule, seed, n):
    g = f.rng(seed)
    cache = f.prefix(stack, n)
    last = None
    feats = []
    responses = []
    for _ in range(2):
        x = f.rand(g, n, 8)
        prev = x * 0 if last is None else last["input"]
        cache, _, features, last = live(stack, cache, x, last)
        feats.append(features)
        responses.append(f.response(rule, x, prev) + 0.25 * f.rand(g, n, 3))
    return {k: torch.cat([z[k] for z in feats]) for k in feats[0]}, torch.cat(responses)


def train(trainset, holdout, steps=STEPS):
    inputs, y = trainset
    valid, t = holdout
    x = torch.stack([inputs[key] for key in BANK])
    v = torch.stack([valid[key] for key in BANK])
    w = torch.zeros(len(BANK), 16, 3, dtype=D, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.04)
    weights = {}
    meta = {}
    for i in range(1, max(steps) + 1):
        opt.zero_grad(set_to_none=True)
        (torch.tanh(x @ w) - y).square().mean((1, 2)).sum().backward()
        opt.step()

        if i in steps:
            with torch.no_grad():
                loss = (torch.tanh(v @ w) - t).square().mean((1, 2))
                for j, k in enumerate(BANK):
                    if k not in meta or loss[j] < meta[k][0]:
                        weights[k] = w[j].detach().clone()
                        meta[k] = (float(loss[j]), i)
    if not f.equal(weights["input"], weights["0"]):
        raise ArithmeticError("different training on identical features")
    for k in f.HEADS:
        weights[k] = f.ridge(inputs[k], y)
        meta[k] = (float((valid[k] @ weights[k] - t).square().mean()), 0)
    weights["ridge"] = f.ridge(inputs["input"], y)

    def best(keys):
        return min(keys, key=lambda k: meta[k][0])

    return weights, meta, best(SITES), best(f.HEADS)


def learned(features, weights, key):
    return torch.tanh(features[key] @ weights[key])


def write(tap, q, mu):
    queries = tap.step.q.clone()
    queries[:, 0] = o.g.s.unit(q)
    return f.emit(tap._replace(step=tap.step._replace(q=queries)), mu)


def infer(weights, taps, features, key, head, mu, old):
    z = {k: learned(features, weights, k) for k in BANK}
    out = {k: write(taps[k + "_0"], z[k], mu) for k in SITES}
    u = taps[key + "_0"]
    out.update(
        native=out[key],
        direct=f.dot(z[key], mu),
        input=f.dot(z["input"], mu),
        output=f.dot(z["output"], mu),
        single=f.dot(features[head] @ weights[head], mu),
        ridge=f.dot(features["input"] @ weights["ridge"], mu),
        erase=write(u, z[key], mu * 0),
        negative=write(u, z[key], -mu),
        ignore=write(u, z[key], old),
    )
    return {k: f.sign(y) for k, y in out.items()}


def trial(env, n=512, tr=512, va=128, steps=STEPS):
    stack = o.t.make(env["net"])
    rule = new_rule(env["rule"])
    weights, meta, key, head = train(
        data(stack, rule, env["train"], tr), data(stack, rule, env["valid"], va), steps
    )

    w = f.rand(f.rng(env["wire"]), n, 3)
    prior = f.scan(f.history(env["history"], w, 4))[0]
    mu = f.decode(prior)[0]
    g = f.rng(env["question"])
    x = f.rand(g, n, 8)
    ref = f.prefix(stack, n)
    saved, taps, features, last = live(stack, ref, x, None)
    first = infer(weights, taps, features, key, head, mu, mu)
    ref = f.plain(stack, ref, x)
    f.check(saved, ref)
    event = f.encode(f.AXIS[None, None].expand(n, -1, -1), w, f.rng(env["intervene"]))
    updated = f.observe(prior, event.x[:, 0], event.y[:, 0])
    revised = f.decode(updated)[0]
    y = f.rand(g, n, 8)
    saved, taps, features, _ = live(stack, saved, y, last)
    second = infer(weights, taps, features, key, head, revised, mu)
    f.check(saved, f.plain(stack, ref, y))
    outputs = {k: torch.stack((first[k], second[k]), 1) for k in first}
    # Only the evaluator can see the true rule.
    phi = torch.stack((f.response(rule, x, x * 0), f.response(rule, y, x)), 1)
    outputs["reference"] = f.sign(f.dot(phi, torch.stack((mu, revised), 1)))
    truth = f.sign(f.dot(phi, w[:, None]))
    return {
        "seeds": env,
        "selected": key,
        "head": head,
        "validation": meta,
        "arms": f.grade(outputs, truth),
    }


def report(rows):
    s = f.summary(rows)

    def passed(arms):
        return all(min(s[k]["pair_gap"], s[k]["pair_loo"]) > 0 for k in arms)

    return {
        "summary": s,
        "rows": rows,
        "positions": dict(Counter(r["selected"] for r in rows)),
        "improved": passed(("single", "ridge")),
        "passed": passed(("direct", "input", "output", "single", "ridge")),
        "note": "The early residual is the input, so the layer 0 query and input map share features but were trained separately. Reference is evaluation only. Every arm has the same controlled experiment, except ignore discards its response. Paired gains and fixes favor the selected adapter.",
    }


if __name__ == "__main__":
    schedule = f.plan(2505001)
    o.t.setup()
    print(
        json.dumps(
            report([trial(e) for e in schedule]), sort_keys=True, allow_nan=False
        )
    )
