"""ANGELFISH. Inject a learned prior into the last recurrent layer for two reads."""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_grouper as g
import rtm_repair_memodaydory_orca as o
import torch
from torch.nn import functional as F

DT = g.DT
BASE = tuple(2304001 + 100 * j for j in range(4))
ARMS = ("carry", "refresh", "off", "output")
STEPS = (24, 48, 72)


def audit(bases):
    rows = []
    flat = []
    for b in bases:
        flat.extend([b, b + 1])
        environments = []
        for k in range(10):
            i = b + 4 + 4 * k
            row = {"wire": i, "past": i + 1, "test": i + 2}
            if k < 6:
                row["feedback"] = i + 3
            environments.append(row)
            flat.extend(row.values())
        rows.append({"net": b, "init": b + 1, "environments": environments})
    if len(set(flat)) != len(flat) or not all(2304001 <= s < 2305000 for s in flat):
        raise ValueError("invalid seed schedule")
    return rows


def draw(seed, n, roles, past=False):
    rng = torch.Generator().manual_seed(seed)

    def rand(k, *dims):
        return torch.randint(k, (n, 3, *dims), generator=rng)

    def sign(*dims):
        return 2 * rand(2, *dims) - 1

    z = sign(4)
    present = (rand(16) < 13) & (roles != 0)
    b = torch.where(present, (z * g.ROLES[roles].long()).sum(2), sign())
    truth = torch.cat((z, b[:, :, None]), 2)
    acts = sign(5)
    rates = torch.tensor([7, 7, 7, 7, 7 if past else 5])
    rewards = truth * acts * torch.where(rand(8, 5) < rates, 1, -1)
    records = g.Ledger(acts.to(torch.int8), rewards.to(torch.int8))
    if past:
        return records
    x = F.normalize(torch.randn(n, 2, 3, generator=rng, dtype=DT), dim=-1)
    return records, x, b


def weights(history):
    z = history.observed()
    v = z[:, :, :4] * z[:, :, 4:]
    logp = torch.log1p((v @ g.ROLES.T) * (117 / 256)).sum(0)
    return torch.softmax(g.PRIOR.log() + logp, dim=1) @ g.ROLES


def belief(w, new):
    z = new.observed()
    early = (w * z[:, :, :4]).sum(2) * (39 / 64)
    measurement = z[:, :, 4] / 4
    return (early + measurement) / (1 + early * measurement)


class Example(NamedTuple):
    mu: torch.Tensor
    questions: torch.Tensor
    y: torch.Tensor


def examples(row, n):
    roles = g.wire(row["wire"])
    past = draw(row["past"], 16, roles, True)
    reports, x, b = draw(row["test"], n, roles)
    truth = g.signed((b[:, None] * x).sum(-1))
    if "feedback" in row:
        rng = torch.Generator().manual_seed(row["feedback"])
        actions = 2 * torch.randint(2, truth.shape, generator=rng) - 1
        rewards = (
            actions
            * truth
            * torch.where(torch.randint(8, truth.shape, generator=rng) == 0, -1, 1)
        )
        truth = actions * rewards
    return Example(belief(weights(past), reports), x, truth)


def combine(rows, n):
    return Example(
        *(torch.cat(t) for t in zip(*(examples(row, n) for row in rows), strict=True))
    )


class Word(NamedTuple):
    lower: torch.Tensor
    step: o.Terms
    read: torch.Tensor


def lower(stack, lo, mid, q):
    lo, h = o.b.native(stack.nets[0], 0, lo, F.pad(q, (0, 5)))
    mid, h = o.b.native(stack.nets[1], 2, mid, h)
    return lo, mid, h


def prep(stack, data):
    lo, mid, hi = (o.t.expand(c, len(data.mu)) for c in stack.prev)
    rows = []
    for question in data.questions.unbind(1):
        lo, mid, h = lower(stack, lo, mid, question)
        step = o.project(stack.nets[2], hi, h)
        hi = step.cache
        rows.append(Word(h, step, o.b.raw(step, hi)))
    return tuple(rows)


def decode(stack, theta, h, step, read):
    x = o.g.post(stack.nets[2], 4, h, step.gate, read, Counter())
    return x @ theta[-9:-1] + theta[-1]


def write(theta, mu):
    return (mu @ theta[:72].reshape(3, 24)).reshape(-1, 4, 3, 2)


def literal(stack, theta, mu, questions, arm):
    # Ask in order. Only the refresh path uses the learned state twice.
    lo, mid, hi = (o.t.expand(c, len(mu)) for c in stack.prev)
    outputs = []
    for i, q in enumerate(questions.unbind(1)):
        lo, mid, h = lower(stack, lo, mid, q)
        step = o.project(stack.nets[2], hi, h)
        hi = step.cache
        if i == 0 or arm == "refresh":
            hi = hi._replace(state=hi.state + write(theta, mu))
        outputs.append(decode(stack, theta, h, step, o.b.raw(step, hi)))
    return torch.stack(outputs, 1)


def projected(stack, theta, mu, questions, prepared, arm):
    out = []
    if arm == "output":
        for x in questions.unbind(1):
            u = torch.cat([mu, x, torch.ones_like(mu[:, :1])], 1)
            out.append(
                torch.tanh(u @ theta[:70].reshape(7, 10)) @ theta[70:80] + theta[80]
            )
        return torch.stack(out, 1)
    if arm != "off":
        delta = write(theta, mu)
    for i, (h, step, read) in enumerate(prepared):
        if arm != "off":
            if i:
                delta = o.transport(step, delta)
                if arm == "refresh":
                    delta = delta + write(theta, mu)
            read = read + (step.q[..., None] * delta).sum(-2) / math.sqrt(3)
        out.append(decode(stack, theta, h, step, read))
    return torch.stack(out, 1)


def fit(stack, initial, arm, train, valid, pre, check, steps=STEPS):
    theta = initial.clone().requires_grad_()
    opt = torch.optim.Adam((theta,), lr=0.035)
    best = -1
    for i in range(1, max(steps) + 1):
        opt.zero_grad(set_to_none=True)
        out = projected(stack, theta, train.mu, train.questions, pre, arm)
        F.softplus(-train.y * out).mean().backward()
        opt.step()
        if i in steps:
            with torch.no_grad():
                score = projected(stack, theta, valid.mu, valid.questions, check, arm)
                hits = int((valid.y == g.signed(score)).all(1).sum())
                if hits > best:
                    best = hits
                    result = theta.detach().clone()
                    record = {"hits": hits, "step": i, "parameters": len(theta)}
    return result, record


def learn(stack, train, valid, seed):
    pre, check = prep(stack, train), prep(stack, valid)
    init = 0.05 * torch.randn(
        81, dtype=DT, generator=torch.Generator().manual_seed(seed)
    )
    params, records = {}, {}
    for arm in ARMS:
        params[arm], records[arm] = fit(
            stack, init[-9:] if arm == "off" else init, arm, train, valid, pre, check
        )
    selected = max(("carry", "refresh"), key=lambda name: records[name]["hits"])
    return params, records, selected


def run(seeds):
    stack = o.t.make(seeds["net"])
    before = [v.clone() for cache in stack.prev for v in cache]
    env = seeds["environments"]
    train = combine(env[:4], 256)
    valid = combine(env[4:6], 128)
    params, meta, selected = learn(stack, train, valid, seeds["init"])
    test = combine(env[6:], 128)
    mu, x, y = test
    pre = prep(stack, test)
    score, errors = {}, {}
    for arm, theta in params.items():
        score[arm] = projected(stack, theta, mu, x, pre, arm)
        if arm in ("carry", "refresh"):
            score[arm + "_direct"] = score[arm]
            score[arm] = literal(stack, theta, mu, x, arm)
            errors[arm] = float((score[arm] - score[arm + "_direct"]).abs().max())
            if not errors[arm] <= 1e-8:
                raise ArithmeticError("recurrence")
    score["chosen"] = score[selected]
    score["direct"] = score[selected + "_direct"]
    score["invert"] = literal(stack, params[selected], -mu, x, selected)
    score["erase"] = literal(stack, params[selected], torch.zeros_like(mu), x, selected)
    score["cube"] = g.predict(mu, x)
    score["linear"] = g.predict(mu, x, True)
    after = [v for cache in stack.prev for v in cache]
    assert all(torch.equal(q, z) for q, z in zip(before, after, strict=True))

    def summary(s):
        row = {}
        for name, v in score.items():
            metrics = g.grade(g.signed(v[s]), y[s], g.signed(score["chosen"][s]))
            # Keep hits for the named arm, discordances for chosen vs the arm.
            metrics["fixed"], metrics["lost"] = metrics["lost"], metrics["fixed"]
            row[name] = metrics
        return row

    return {
        "seeds": seeds,
        "fit": meta,
        "selected": selected,
        "max_abs": errors,
        "network": summary(slice(None)),
        "environments": [summary(slice(128 * i, 128 * i + 128)) for i in range(4)],
    }


def result(rows):
    return {
        "rows": rows,
        "networks": g.summary([r["network"] for r in rows], "chosen"),
        "environments": g.summary(
            [e for r in rows for e in r["environments"]], "chosen"
        ),
        "note": "First, second and pair hits are for the named arm. Fixed, lost and gaps favor the chosen learned write. Pair changed means any changed prediction. Only refresh needs three additional means between questions. Test branches leave the original cache intact. No claim about other dialogue. 15 observations per event in each environment plus 16 historical events and two noisy training or validation actions per training or validation event.",
    }


if __name__ == "__main__":
    table = audit(BASE)
    o.t.setup()
    print(
        json.dumps(
            result([run(seeds) for seeds in table]), sort_keys=True, allow_nan=False
        )
    )
