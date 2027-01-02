"""TRUMPETFISH. Read several frozen query and gate products through temporary slots."""

import json
import math
from collections import Counter

import rtm_repair_memodaydory_needlefish as f
import torch

D, o = f.D, f.o
ARMS = ("all", "gated", "absolute")
SCALE = 1 / 64


def new_rule(seed):
    a, b = f.rule(seed)
    return 1.25 * a, 1.5 * b


def live(stack, cache, x, prev):
    saved, taps, features = f.ticket(stack, cache, x, prev)
    for k in ("gated", "absolute"):
        columns = []
        for h in (0, 2, 4):
            t = taps[f"{h}_0"].step
            gate = t.gate.view(len(x), 4, 1, 2)
            if k == "absolute":
                gate = gate.abs()
            columns.append((t.q[..., None] * gate).flatten(1))
        features[k] = torch.cat(columns, 1)
    return saved, taps, features


def calibrate(stack, rule, seed, n):
    g = f.rng(seed)
    old = torch.zeros(n, 8, dtype=D)
    cache = f.prefix(stack, n)
    rows = []
    labels = []
    for _ in range(2):
        x = f.rand(g, n, 8)
        cache, _, features = live(stack, cache, x, old)
        labels.append(f.response(rule, x, old) + 0.25 * f.rand(g, n, 3))
        old = x
        rows.append(features)
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}, torch.cat(labels)


def fit(stack, rule, env, n=768, m=256):
    train, y = calibrate(stack, rule, env["train"], n)
    valid, t = calibrate(stack, rule, env["valid"], m)
    model = {}
    meta = {}
    for key, x in train.items():
        for penalty in (0.001, 0.1, 10.0):
            w = torch.linalg.solve(
                x.T @ x + penalty * torch.eye(x.shape[-1], dtype=D), x.T @ y
            )
            err = float((valid[key] @ w - t).square().sum())
            if key not in model or err < meta[key][0]:
                model[key] = w
                meta[key] = (err, penalty)

    def select(keys):
        return min(keys, key=lambda k: meta[k][0])

    return model, meta, select(ARMS), select(f.HEADS)


def recover(tap, state):
    net, h, step, _ = tap
    raw = o.b.raw(step, step.cache._replace(state=state))
    hidden = o.g.post(net, 4, h, step.gate, raw, Counter())
    k = o.g.cache._MIX
    mat = net.w[k + "out_proj.weight"] * net.w[k + "norm.weight"][None]
    normalized = torch.linalg.solve(mat, (hidden - h).T).T.reshape(len(h), 2, 4)
    gap = 1 - normalized.square().mean(2, keepdim=True)
    ok = (gap > 0).all((1, 2))
    pre = normalized * (net.c["rms_norm_eps"] / torch.where(gap > 0, gap, 1.0)).sqrt()
    return pre, normalized, ok


def read(taps, coef, mode):
    n = len(coef)
    result = torch.zeros(n, dtype=D)
    plain = torch.zeros_like(result)
    valid = torch.ones(n, dtype=torch.bool)
    for h, v in zip((0, 2, 4), coef.chunk(3, 1), strict=True):
        tap = taps[f"{h}_0"]
        gate = tap.step.gate.view(n, 4, 1, 2)
        if mode == "all":
            state = torch.zeros_like(tap.step.cache.state)
            state[:, ::2, :, 0] = v.reshape(n, 2, 3)
        else:
            state = v.reshape(n, 4, 3, 2)
            if mode == "absolute":
                state = state * torch.sign(gate)
        raw, normalized, ok = recover(tap, state * SCALE)
        valid &= ok
        if mode == "all":
            scale = gate[:, ::2, 0, 0]
            valid &= (scale != 0).all(1)
            denom = torch.where(scale != 0, scale, 1.0)
            raw = raw[:, :, 0] / denom
            normalized = normalized[:, :, 0] / denom
        result += raw.flatten(1).sum(1) * math.sqrt(3) / SCALE
        plain += normalized.flatten(1).sum(1)
    return result, plain, valid


def scores(model, chosen, head, taps, features, mu, old):
    out = {
        k: f.dot(features[k] @ model[k], mu) for k in (*ARMS, "input", "output", head)
    }
    out["single"] = out.pop(head)
    errors = {}
    for k in ARMS:
        coef = mu @ model[k].T
        y, approx, ok = read(taps, coef, k)
        errors[k] = {"abs": float((y - out[k]).abs().max()), "failed": int((~ok).sum())}
        out["read_" + k] = torch.where(ok, y, torch.zeros_like(y))
        if k == chosen:
            out["native"] = out["read_" + k]
            out["direct"] = out[k]
            out["normalized"] = approx
            out["erase"] = read(taps, coef * 0, k)[0]
            out["opposite"] = read(taps, -coef, k)[0]
            out["ignore"] = read(taps, old @ model[k].T, k)[0]
    return {k: f.sign(v) for k, v in out.items()}, errors


def trial(env, n=512, train=768, valid=256):
    stack = o.t.make(env["net"])
    rule = new_rule(env["rule"])
    model, meta, chosen, head = fit(stack, rule, env, train, valid)
    w = f.rand(f.rng(env["wire"]), n, 3)
    old = f.scan(f.history(env["history"], w, 5))[0]
    mu = f.decode(old)[0]
    g = f.rng(env["question"])
    x = f.rand(g, n, 8)
    clean = f.prefix(stack, n)
    cache, taps, features = live(stack, clean, x, x * 0)
    first, err = scores(model, chosen, head, taps, features, mu, mu)
    clean = f.plain(stack, clean, x)
    f.check(cache, clean)
    response = f.encode(
        f.AXIS[None, None].expand(n, -1, -1), w, f.rng(env["intervene"])
    )
    new = f.observe(old, response.x[:, 0], response.y[:, 0])
    x2 = f.rand(g, n, 8)
    cache, taps, features = live(stack, cache, x2, x)

    later, err2 = scores(model, chosen, head, taps, features, f.decode(new)[0], mu)
    f.check(cache, f.plain(stack, clean, x2))
    pred = {k: torch.stack((first[k], later[k]), 1) for k in first}
    truth = f.sign(
        torch.stack(
            [f.dot(w, f.response(rule, x, x * 0)), f.dot(w, f.response(rule, x2, x))], 1
        )
    )
    return {
        "seeds": env,
        "selected": chosen,
        "head": head,
        "fit": meta,
        "slots": len(model[chosen]),
        "arms": f.grade(pred, truth),
        "errors": [err, err2],
    }


def report(rows):
    sums = f.summary(rows)
    diagnostics = {
        k: {
            "failed": sum(r[k]["failed"] for t in rows for r in t["errors"]),
            "abs": max(r[k]["abs"] for t in rows for r in t["errors"]),
        }
        for k in ARMS
    }
    return {
        "rows": rows,
        "summary": sums,
        "positions": dict(Counter(t["selected"] for t in rows)),
        "single_pass": sums["single"]["pair_loo"] > 0
        and sums["single"]["pair_gap"] > 0,
        "diagnostics": diagnostics,
        "note": "Each tool uses two new questions and an intervening probe. Gate-conditioned spectra are projected out by an 8x8 solve per site. Slots count nonempty dynamic FP64 coefficients excluding the posterior and temporary intermediates. Direct means the same trained feature map. Failed reads return zero before the positive tie rule. Correlated controls are not separate tools.",
    }


if __name__ == "__main__":
    schedule = f.plan(2504001)
    o.t.setup()
    print(
        json.dumps(
            report([trial(e) for e in schedule]), sort_keys=True, allow_nan=False
        )
    )
