"""OCTOPUS. Fit internal policy scores directly from observed terminal reward.

No teacher labels reach train_model or select. Candidate costs are fixed.
A global score array is built only for the competing direct controls.
"""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_haddock as h
import rtm_repair_memodaydory_oyster as y
import torch

o = h.o
COEFF = (17, 4, 7, 2)
FEE = 2
SITES = (0, 1, 3)
ROLES = (
    "net",
    "history",
    "inner",
    "train_prefix",
    "inner_prefix",
    "init",
    "trial",
    "trial_prefix",
)
CHECKS = (32, 64, 96, 128)


def audit(masters):
    plan = [{k: m + i for i, k in enumerate(ROLES)} for m in masters]
    seeds = [s for p in plan for s in p.values()]
    if len(seeds) != len(set(seeds)) or not all(2103001 <= s < 2104000 for s in seeds):
        raise ValueError("seed range or collision")
    return plan


class Batch(NamedTuple):
    r: torch.Tensor
    mid: object
    tape: list
    route: torch.Tensor
    wanted: tuple


def targets(log):
    return (log.a * log.reward, log.b * log.reward)


def prepare(stack, log, seed, offset):
    x = h.inputs(seed, log.r, offset)
    cache = o.setup(stack, x)
    return Batch(
        x.reports,
        cache[1],
        o.prepare(stack, cache, log.a, log.z),
        o.token(log.a, log.z) - 12,
        targets(log),
    )


def features(stack, batch, diff, idx, site):
    if site == 3:
        return o.training_hidden(stack, batch.mid, batch.tape, diff, idx)
    if site not in (0, 1):
        raise ValueError("unsupported site")
    rows = []
    for p in batch.tape:
        raw = p.raw[idx]
        if diff is not None:
            raw = raw + (p.axis[idx][..., None] * diff).sum(-2)
        rows.append(
            raw.flatten(1)
            if site == 0
            else o.g.post(stack.nets[0], 0, p.x[idx], p.gate[idx], raw, Counter())
        )
    return rows


def objective(stack, fit, batch, site, idx, active=True, clean=None):
    if clean is None:
        delta = o.write(fit, batch.r[idx]) if active else None
        early, later = features(stack, batch, delta, idx, site)
    else:
        early, later = [v[idx] for v in clean]
    a = h.read(fit, early)
    b = h.read(fit, later, batch.route[idx])
    return (a - batch.wanted[0][idx]).square().mean() + (
        b - batch.wanted[1][idx]
    ).square().mean()


def train_model(stack, initial, train, valid, site, active=True):
    fit = h.Model(*(p.detach().clone().requires_grad_() for p in initial))
    fit.write.requires_grad_(active)
    opt = torch.optim.Adam([p for p in fit if p.requires_grad], lr=0.0125)
    clean = None if active else features(stack, train, None, slice(None), site)
    losses = []
    if len(train.r) % 128:
        raise ValueError("incomplete batch")
    for step in range(1, max(CHECKS) + 1):
        j = (step - 1) * 128 % len(train.r)
        opt.zero_grad(set_to_none=True)
        loss = objective(stack, fit, train, site, slice(j, j + 128), active, clean)
        loss.backward()
        opt.step()
        if step in CHECKS:
            with torch.no_grad():
                score = float(objective(stack, fit, valid, site, slice(None), active))
            if not math.isfinite(score):
                raise ArithmeticError("nonfinite validation")
            if not losses or score < min(losses):
                frozen = h.Model(*(p.detach().clone() for p in fit))
            losses.append(score)
    return frozen, {
        "site": site,
        "best": min(losses),
        "step": CHECKS[losses.index(min(losses))],
        "losses": losses,
    }


def select(info):
    return min(SITES, key=lambda i: (info[i]["best"], i))


def tick(stack, fit, prev, word, site, final=False):
    lo, mid, hi = prev.caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][word]
    lower = o.project(stack.nets[0], lo, x)
    raw = o.b.raw(lower, lower.cache)
    delta = None
    if prev.residual is not None:
        delta = o.transport(lower, prev.residual)
        raw = raw + (lower.q[..., None] * delta).sum(-2) / math.sqrt(lower.q.size(-1))
    h1 = o.g.post(stack.nets[0], 0, x, lower.gate, raw, Counter())
    middle = o.project(stack.nets[1], mid, h1)
    h3 = o.emit(stack.nets[1], 2, h1, middle)
    hi, h4 = o.b.native(stack.nets[2], 4, hi, h3)
    state = o.State((lower.cache, middle.cache, hi), delta)
    head = {0: raw.flatten(1), 1: h1, 3: h3}[site]
    logit = h.read(fit, head, word - 12 if final else None)
    return o.Record(state, h1, h3, h4, middle.key, middle.gate, middle.beta, logit)


def decide(stack, fit, prefix, x, ask, finish, site, mode):
    carrier = "literal" if mode in ("reset", "reverse") else mode
    start = o.begin(
        prefix, fit, (-x.reports if mode == "reverse" else x.reports), carrier
    )
    word = o.decision_token(len(x.prefix))
    early = tick(stack, fit, start, word, site)
    a = o.b.classify(early.logit - FEE / 32)
    z = ask(a)
    after = (
        early.next
        if mode != "reset"
        else tick(stack, fit, o.State(prefix, None), word, site).next
    )
    later = tick(stack, fit, after, o.token(a, z), site, True)
    b = o.b.classify(later.logit)
    return o.Observation(a, z, b, finish(a, b)), (early, later)


def evaluate(pred, ref, r, wire):
    score = pred.y == 1
    baseline = ref.y == 1
    h0, s, t, d = wire
    x, w, c = r.T
    # These are evaluator quantities after commitment.
    optimal_a = (h0 * c) == pred.a
    optimal_b = (torch.where(pred.z < 0, s * x, t * w) * pred.a**d) == pred.b
    expected = y.rate(r, pred.a, pred.z, pred.b, wire, COEFF)
    fee = FEE * int((pred.a > 0).sum())
    return {
        "first": int(optimal_a.sum()),
        "second": int(optimal_b.sum()),
        "both": int((optimal_a & optimal_b).sum()),
        "hits": int(score.sum()),
        "fee32": fee,
        "net32": int(score.sum()) * 32 - fee,
        "expected_net32": int(expected.sum()) - fee,
        "fixed": int((baseline & ~score).sum()),
        "lost": int((~baseline & score).sum()),
    }


@torch.no_grad()
def trial(stack, models, chosen, plain, r, env, seed, wire, controls):
    x = h.inputs(seed, r, 24)
    prefix = o.setup(stack, x)
    paths = {}
    records = {}
    settings = {f"site{i}": (models[i], i, "literal") for i in SITES}
    settings.update(
        {
            name: (models[chosen], chosen, name)
            for name in ("off", "reverse", "reset", "direct")
        }
    )
    settings["base"] = (plain, 3, "off")
    for k, (model, site, mode) in settings.items():
        paths[k], records[k] = decide(
            stack, model, prefix, x, env.ask, env.finish, site, mode
        )
    name = f"site{chosen}"
    paths["selected"] = ref = paths[name]
    for key, q in controls.items():
        obs = y.act(y.optimize(q, FEE, 2), r, env.ask, env.finish)
        paths[key] = o.Observation(obs.a, obs.z, obs.b, obs.reward)
    worst = max(
        e["maximum"]
        for u, v in zip(records[name], records["direct"], strict=True)
        for e in o.difference(u, v).values()
    )
    mismatch = sum(
        int((a != b).sum()) for a, b in zip(ref, paths["direct"], strict=True)
    )
    return {
        "metrics": {k: evaluate(v, ref, r, wire) for k, v in paths.items()},
        "maximum": worst,
        "mismatch": mismatch,
    }


def run(plan, wire):
    stack = o.t.make(plan["net"])
    history = y.history(plan["history"], 4096, wire, COEFF)
    inner = y.history(plan["inner"], 1024, wire, COEFF)
    train = prepare(stack, history, plan["train_prefix"], 16)
    valid = prepare(stack, inner, plan["inner_prefix"], 20)
    initial = h.initialize(plan["init"])
    models = {}
    details = {}
    for i in SITES:
        models[i], details[i] = train_model(stack, initial, train, valid, i)
    plain, base = train_model(stack, initial, train, valid, 3, False)
    chosen = select(details)
    q, _, cells, info = y.fit(history, inner)
    r, env = y.draw(plan["trial"], 512, wire, COEFF)
    result = trial(
        stack,
        models,
        chosen,
        plain,
        r,
        env,
        plan["trial_prefix"],
        wire,
        {"learned": q, "cells": cells},
    )
    return {
        "seeds": plan,
        "wire": wire,
        "sites": details,
        "chosen": chosen,
        "base": base,
        "direct_terms": info["k"],
        **result,
    }


def summarize(rows):
    metrics = {}
    for name, record in rows[0]["metrics"].items():
        out = {k: sum(r["metrics"][name][k] for r in rows) for k in record}
        for k in ("hits", "net32", "expected_net32"):
            differences = [
                r["metrics"]["selected"][k] - r["metrics"][name][k] for r in rows
            ]
            out["leave_" + k] = sum(differences) - max(differences)
        metrics[name] = out
    return {
        "n": len(rows) * 512,
        "sites": [r["chosen"] for r in rows],
        "metrics": metrics,
        "beats_base": all(
            metrics["selected"][k] > metrics["base"][k] for k in ("hits", "net32")
        ),
        "beats_direct": all(
            metrics["selected"][k] > metrics[m][k] and metrics[m]["leave_" + k] > 0
            for m in ("learned", "cells", "direct")
            for k in ("hits", "net32")
        ),
        "max_error": max(r["maximum"] for r in rows),
        "exact": all(r["maximum"] <= 1e-8 and r["mismatch"] == 0 for r in rows),
    }


if __name__ == "__main__":
    plans = iter(audit([2103001 + 100 * j for j in range(8)]))
    o.t.setup()
    groups = {}
    for g, wires in y.families().items():
        rows = [run(next(plans), wires[i]) for i in (1, 2, 5, 6)]
        groups[g] = {"rows": rows, "summary": summarize(rows)}
    print(
        json.dumps(
            {
                "groups": groups,
                "fee32": FEE,
                "note": "No teacher: both internal targets are signed observed terminal rewards. Conditional expected utilities average terminal noise only. Networks and wires vary together.",
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
