"""MOONFISH. Compare reading a protected relation column in or outside the model."""

import json
import math
from typing import NamedTuple

import rtm_repair_memodaydory_angelfish as a
import torch
from torch.nn import functional as F

g, o, DT = a.g, a.o, a.DT
BASE = tuple(2307001 + 100 * j for j in range(4))
DIMS = {"two": 11, "full": 25, "output": 2, "off": 9}


def audit(bases):
    rows = []
    flat = []
    for b in bases:
        flat.extend([b, b + 1])
        env = []
        for k in range(10):
            i = b + 4 + 4 * k
            row = {"wire": i, "past": i + 1, "test": i + 2}
            if k < 6:
                row["feedback"] = i + 3
            env.append(row)
            flat.extend(row.values())
        rows.append({"net": b, "init": b + 1, "environments": env})
    if len(set(flat)) != len(flat) or not all(2307001 <= s < 2308000 for s in flat):
        raise ValueError("invalid seed")
    return rows


def examples(row, n):
    roles = g.wire(row["wire"])
    past = g.draw(row["past"], 24, roles, True)
    reports, q, b = g.draw(row["test"], n, roles)
    x = F.normalize(q, dim=-1)
    y = g.signed((b[:, None] * x).sum(-1))
    if "feedback" in row:
        rng = torch.Generator().manual_seed(row["feedback"])
        actions = 2 * torch.randint(2, y.shape, generator=rng) - 1
        rewards = (
            actions
            * y
            * torch.where(torch.randint(8, y.shape, generator=rng) == 0, -1, 1)
        )
        y = actions * rewards
    mu = g.estimate(g.coefficients(g.sufficient(past), "soft"), reports)
    return a.Example(mu, x, y)


def combine(env, n):
    return a.Example(
        *(torch.cat(t) for t in zip(*(examples(s, n) for s in env), strict=True))
    )


def odd(v):
    return torch.cat([v, v.prod(-1, keepdim=True)], -1)


def query(x):
    s = x @ g.CUBE.T
    if (s == 0).any():
        raise ValueError("ambiguous input boundary")
    return g.signed(s).to(DT) @ odd(g.CUBE) / 8


def column(theta, arm, mu):
    v = odd(mu)
    if arm == "full":
        return v @ theta[:16].reshape(4, 4)
    return v * torch.stack((theta[0], theta[0], theta[0], theta[1]))


def patch(step, desired):
    q = step.q[:, 0]
    p = step.cache.state[:, 0, :, 0]
    change = (math.sqrt(3) * desired - (q * p).sum(1)) / q.square().sum(1)
    state = step.cache.state.clone()
    state[:, 0, :, 0] = p + q * change[:, None]
    return step.cache._replace(state=state)


def raw_slot(read, desired):
    out = read.clone()
    out[:, 0, 0] = desired
    return out


class State(NamedTuple):
    lo: object
    mid: object
    hi: object
    relation: torch.Tensor


def tick(stack, theta, prev, question, keep):
    lo, mid, h = a.lower(stack, prev.lo, prev.mid, question)
    step = o.project(stack.nets[2], prev.hi, h)
    desired = (prev.relation * query(question)).sum(1)
    written = patch(step, desired)
    out = a.decode(stack, theta, h, step, o.b.raw(step, written))
    return State(lo, mid, step.cache if keep else written, prev.relation), out


def sequence(stack, theta, arm, data, keep=True):
    old = State(
        *(o.t.expand(c, len(data.mu)) for c in stack.prev), column(theta, arm, data.mu)
    )
    new, y = tick(stack, theta, old, data.questions[:, 0], keep)
    final, z = tick(stack, theta, new, data.questions[:, 1], keep)
    return torch.stack([y, z], 1), (new, final)


def prep(stack, data):
    return [
        (word, query(x))
        for word, x in zip(a.prep(stack, data), data.questions.unbind(1), strict=True)
    ]


def scores(stack, theta, arm, mu, words, stop=False):
    if arm != "off":
        col = column(theta, arm, mu)
    ys = []
    for (h, step, read), direction in words:
        if arm != "off":
            desired = (col * direction).sum(1)
            if stop or arm == "output":
                ys.append(desired)
                continue
            read = raw_slot(read, desired)
        ys.append(a.decode(stack, theta, h, step, read))
    return torch.stack(ys, 1)


def train(stack, init, arm, data, valid, words, held, steps=a.STEPS):
    theta = init.clone().requires_grad_()
    optim = torch.optim.Adam((theta,), lr=0.035)
    best = -1
    for i in range(1, max(steps) + 1):
        optim.zero_grad(set_to_none=True)
        logit = scores(stack, theta, arm, data.mu, words)
        F.softplus(-data.y * logit).mean().backward()
        optim.step()
        if i in steps:
            with torch.no_grad():
                hits = int(
                    (g.signed(scores(stack, theta, arm, valid.mu, held)) == valid.y)
                    .all(1)
                    .sum()
                )
            if hits > best:
                best = hits
                result = theta.detach().clone()
                info = {"step": i, "pair": hits, "parameters": len(theta)}
    return result, info


def check(stack, data, states):
    lo, mid, hi = (o.t.expand(c, len(data.mu)) for c in stack.prev)
    hits = []
    for i, state in enumerate(states):
        lo, mid, h = a.lower(stack, lo, mid, data.questions[:, i])
        hi = o.project(stack.nets[2], hi, h).cache
        valid = torch.ones(len(h), dtype=torch.bool)
        for x, y in zip((lo, mid, hi), state[:3], strict=True):
            for u, v in zip(x, y, strict=True):
                valid &= (
                    u.contiguous().view(torch.uint8).reshape(len(h), -1)
                    == v.contiguous().view(torch.uint8).reshape(len(h), -1)
                ).all(1)
        hits.append(int(valid.sum()))
    return hits


def summarize(scores, truth, sl):
    ref = g.signed(scores["chosen"][sl])
    row = {}
    for key, v in scores.items():
        d = g.grade(g.signed(v[sl]), truth[sl], ref)
        d["fixed"], d["lost"] = d["lost"], d["fixed"]
        row[key] = d
    return row


def run(seeds):
    stack = o.t.make(seeds["net"])
    env = seeds["environments"]
    data, valid = combine(env[:4], 256), combine(env[4:6], 128)
    init = 0.05 * torch.randn(
        25, dtype=DT, generator=torch.Generator().manual_seed(seeds["init"])
    )
    words, held = prep(stack, data), prep(stack, valid)
    params, meta = {}, {}
    for arm, n in DIMS.items():
        start = init[:2] if arm == "output" else torch.cat((init[: n - 9], init[-9:]))
        params[arm], meta[arm] = train(stack, start, arm, data, valid, words, held)
    choice = max(("two", "full"), key=lambda k: meta[k]["pair"])
    theta = params[choice]
    test = combine(env[6:], 128)
    mu, x, y = test
    prepared = prep(stack, test)
    table, errors = {}, {}
    for arm, w in params.items():
        direct = scores(stack, w, arm, mu, prepared)
        if arm in ("two", "full"):
            table[arm], _ = sequence(stack, w, arm, test)
            errors[arm] = float((table[arm] - direct).abs().max())
            if not errors[arm] <= 1e-8:
                raise ArithmeticError("direct")
            table[arm + "_direct"] = direct
        else:
            table[arm] = direct
    table["chosen"], protected = sequence(stack, theta, choice, test)
    table["direct"] = table[choice + "_direct"]
    table["leak"], changed = sequence(stack, theta, choice, test, False)
    table["erase"], _ = sequence(
        stack, theta, choice, test._replace(mu=torch.zeros_like(mu))
    )
    table["invert"], _ = sequence(stack, theta, choice, test._replace(mu=-mu))
    table["scalar"] = scores(stack, theta, choice, mu, prepared, True)
    table["cube"] = g.predict(mu, x)
    table["linear"] = g.predict(mu, x, True)

    oddscore = torch.stack([(odd(mu) * v).sum(1) for _, v in prepared], 1)
    full = torch.stack(
        [(g.distribution(mu) * g.signed(q @ g.CUBE.T)).sum(1) for q in x.unbind(1)], 1
    )
    errors["moment"] = float((oddscore - full).abs().max())
    if not errors["moment"] < 1e-12:
        raise ArithmeticError("cube")
    return {
        "seeds": seeds,
        "choice": choice,
        "fit": meta,
        "max_abs": errors,
        "protected": check(stack, test, protected),
        "leak": check(stack, test, changed),
        "network": summarize(table, y, slice(None)),
        "environments": [
            summarize(table, y, slice(128 * i, 128 * i + 128)) for i in range(4)
        ],
    }


def result(rows):
    return {
        "rows": rows,
        "networks": g.summary([r["network"] for r in rows], "chosen"),
        "environments": g.summary(
            [e for r in rows for e in r["environments"]], "chosen"
        ),
        "note": "One four-value FP64 column persists per branch, 32 bytes excluding layout and history. The eight sign corners generate a prescribed question basis. Ledger and observation costs are not removed. Fixed, lost and gaps favor the selected protected intervention. Scalar uses the same projection before the native gate without fitting a new sign. Protected and leak count events whose ordinary caches still match exactly after each read, not output equality.",
    }


if __name__ == "__main__":
    table = audit(BASE)
    o.t.setup()
    print(
        json.dumps(
            result([run(seeds) for seeds in table]), sort_keys=True, allow_nan=False
        )
    )
