"""HADDOCK. Learn a persistent write from delayed rewards and read it twice.

The paired readers have identical trainable tensors. The split reader indexes
one head by the current paid token. The joint reader sees only the same h3
and uses all four heads. A separate policy carries just a two-bit plan after
its first choice. No policy sees an unselected device observation.
"""

import json
import math
from copy import deepcopy
from typing import NamedTuple

import rtm_repair_memodaydory_orca as o
import rtm_repair_memodaydory_oyster as y
import torch
from torch.nn import functional as F

MASTERS = tuple(2102001 + 100 * j for j in range(8))
INDEX = (0, 3, 4, 7)
COEFF = (17, 3, 7, 2)
FEE = 2
BATCH = 128
STEPS = 96
TOL = 1e-8
MODES = ("split", "joint", "base", "off", "negate", "reset", "direct")


def audit_seeds(masters):
    names = (
        "network",
        "history",
        "selection",
        "history_prefix",
        "initial",
        "test",
        "test_prefix",
    )
    rows = [{k: s + i for i, k in enumerate(names)} for s in masters]
    flat = [v for row in rows for v in row.values()]
    if len(set(flat)) != len(flat) or not all(2102001 <= x <= 2102999 for x in flat):
        raise ValueError("seed collision or out of range")
    return rows


def inputs(seed, reports, lo):
    prefix = lo + torch.randint(
        4, (len(reports),), generator=torch.Generator().manual_seed(seed)
    )
    return o.Inputs(prefix, reports.to(o.DT))


class Model(NamedTuple):
    write: torch.Tensor
    first: torch.Tensor
    vote: torch.Tensor
    branches: torch.Tensor
    combine: torch.Tensor


def initialize(seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, dtype=o.DT, generator=rng)

    return Model(
        0.025 * rand(3, 24),
        0.3 * rand(9, 24),
        0.1 * rand(24),
        0.3 * rand(4, 9, 16),
        0.1 * rand(4, 16),
    )


def read(fit, h3, route=None, joint=False):
    """Route 0..3 is determined solely by (a,z). No final output biases."""
    x = o.b.augmented(h3)
    if route is None:
        return torch.tanh(x @ fit.first) @ fit.vote
    if joint:
        hidden = torch.tanh(x @ fit.branches.transpose(0, 1).reshape(9, 64))
        return (hidden @ fit.combine.flatten()) / 2
    hidden = torch.bmm(x[:, None], fit.branches.index_select(0, route)).squeeze(1)
    return (torch.tanh(hidden) * fit.combine.index_select(0, route)).sum(1)


class Lesson(NamedTuple):
    reports: torch.Tensor
    middle: object
    known: list
    route: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor


def prepare(stack, history, q, seed):
    x = inputs(seed, history.r, 16)
    cache = o.setup(stack, x)
    known = o.prepare(stack, cache, history.a, history.z)
    # Only the teacher's first decision is free. Its second target conditions
    # on each logged action and the observation actually purchased for it.
    return Lesson(
        x.reports,
        cache[1],
        known,
        o.token(history.a, history.z) - 12,
        y.first(q, history.r, FEE),
        y.second(q, history.r, history.a, history.z),
    )


def learn(stack, lesson, initial, mode):
    if mode not in ("split", "joint", "base") or len(lesson.reports) % BATCH:
        raise ValueError("bad mode or incomplete batch")
    fit = Model(*(p.detach().clone().requires_grad_(True) for p in initial))
    if mode == "base":
        fit.write.requires_grad_(False)
        fixed = o.training_hidden(stack, lesson.middle, lesson.known, None, slice(None))
    optim = torch.optim.Adam([p for p in fit if p.requires_grad], lr=0.025)
    for step in range(STEPS):
        start = step * BATCH % len(lesson.reports)
        idx = slice(start, start + BATCH)
        if mode == "base":
            h0, h1 = (h[idx] for h in fixed)
        else:
            delta = o.write(fit, lesson.reports[idx])
            h0, h1 = o.training_hidden(stack, lesson.middle, lesson.known, delta, idx)
        first = read(fit, h0)
        second = read(fit, h1, lesson.route[idx], mode == "joint")
        loss = (
            F.softplus(-lesson.first[idx] * first).mean()
            + F.softplus(-lesson.second[idx] * second).mean()
        )
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return Model(*(p.detach() for p in fit))


def tick(stack, fit, old, word, second=False, joint=False):
    """ORCA recurrence with exactly the registered head for the current word."""
    lo, mid, hi = old.caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][word]
    lower = o.project(stack.nets[0], lo, x)
    delta = extra = None
    if old.residual is not None:
        delta = o.transport(lower, old.residual)
        extra = (delta * lower.q[..., None]).sum(-2) / math.sqrt(lower.q.size(-1))
    h1 = o.emit(stack.nets[0], 0, x, lower, extra)
    middle = o.project(stack.nets[1], mid, h1)
    h3 = o.emit(stack.nets[1], 2, h1, middle)
    hi, h4 = o.b.native(stack.nets[2], 4, hi, h3)
    state = o.State((lower.cache, middle.cache, hi), delta)
    logit = read(fit, h3, word - 12 if second else None, joint)
    return o.Record(state, h1, h3, h4, middle.key, middle.gate, middle.beta, logit)


def neural(stack, fit, cache, x, env, mode):
    if mode not in MODES:
        raise ValueError("unknown policy")
    carrier = (
        "off"
        if mode in ("base", "off")
        else "direct"
        if mode == "direct"
        else "literal"
    )
    start = o.begin(cache, fit, -x.reports if mode == "negate" else x.reports, carrier)
    token = o.decision_token(len(x.prefix))
    early = tick(stack, fit, start, token)
    a = o.b.classify(early.logit)
    z = env.ask(a)
    after = early.next
    if mode == "reset":
        after = tick(stack, fit, o.State(cache, None), token).next
    later = tick(stack, fit, after, o.token(a, z), True, mode == "joint")
    b = o.b.classify(later.logit)
    return o.Observation(a, z, b, env.finish(a, b)), (early, later)


def plan(q, r):
    """Precompute two possible *decisions* from the fitted law, never outcomes."""
    a = y.first(q, r, FEE)
    one = torch.ones_like(a)
    low = y.second(q, r, a, -one)
    high = y.second(q, r, a, one)
    return a, (low > 0).long() + 2 * (high > 0).long()


def commit(a, code, env):
    z = env.ask(a)
    b = 2 * ((code >> (z > 0).long()) & 1) - 1
    return o.Observation(a, z, b, env.finish(a, b))


def grade(obs, split, desired_a, desired_b):
    hit = obs.y == 1
    reference = split.y == 1
    first, second = obs.a == desired_a, obs.b == desired_b
    return {
        "first": int(first.sum()),
        "second": int(second.sum()),
        "both": int((first & second).sum()),
        "positive": int((obs.a > 0).sum()),
        "hits": int(hit.sum()),
        "net32": int((hit.long() * 32 - FEE * (obs.a > 0).long()).sum()),
        "changed_a": int((obs.a != split.a).sum()),
        "changed_b": int((obs.b != split.b).sum()),
        "fixed": int((reference & ~hit).sum()),
        "lost": int((~reference & hit).sum()),
    }


@torch.no_grad()
def evaluate(stack, models, q, r, env, seed):
    x = inputs(seed, r, 24)
    cache = o.setup(stack, x)
    results, records = {}, {}
    for mode in MODES:
        fit = models[mode] if mode in ("joint", "base") else models["split"]
        results[mode], records[mode] = neural(stack, fit, cache, x, deepcopy(env), mode)
    a, code = plan(q, r)
    results["bits"] = commit(a, code, deepcopy(env))
    metrics = {
        name: grade(obs, results["split"], a, y.second(q, r, obs.a, obs.z))
        for name, obs in results.items()
    }
    if metrics["bits"]["both"] != len(r):
        raise AssertionError("two-bit teacher mismatch")
    errors = [
        o.difference(left, right)
        for left, right in zip(records["split"], records["direct"], strict=True)
    ]
    return {
        "n": len(r),
        "tests_per_policy": 2 * len(r),
        "metrics": metrics,
        "maximum": max(e["maximum"] for row in errors for e in row.values()),
        "mismatch": {
            k: int((left != right).sum())
            for k, left, right in zip(
                o.Observation._fields, results["split"], results["direct"], strict=True
            )
        },
    }


def run(seeds, wire):
    stack = o.t.make(seeds["network"])
    train = y.history(seeds["history"], 2048, wire, COEFF)
    valid = y.history(seeds["selection"], 1024, wire, COEFF)
    q, _, _, info = y.fit(train, valid)
    lesson = prepare(stack, train, q, seeds["history_prefix"])
    initial = initialize(seeds["initial"])
    models = {
        name: learn(stack, lesson, initial, name) for name in ("split", "joint", "base")
    }
    r, env = y.draw(seeds["test"], 512, wire, COEFF)
    return {
        "wire": wire,
        "seeds": seeds,
        "k": info["k"],
        "result": evaluate(stack, models, q, r, env, seeds["test_prefix"]),
    }


def summarize(rows):
    def merge(items, key):
        if isinstance(items[0], dict):
            return {k: merge([r[k] for r in items], k) for k in items[0]}
        return max(items) if key == "maximum" else sum(items)

    total = merge(rows, "")
    for mode, values in total["metrics"].items():
        for metric in ("hits", "net32"):
            gains = [
                r["metrics"]["split"][metric] - r["metrics"][mode][metric] for r in rows
            ]
            values["leave_" + metric] = sum(gains) - max(gains)
    m = total["metrics"]
    total["split_beats_joint"] = all(
        m["split"][goal] > m["joint"][goal] for goal in ("hits", "net32")
    )
    total["expanded_ok"] = total["maximum"] <= TOL and not any(
        total["mismatch"].values()
    )
    total["strict_direct_gain"] = all(
        m[control]["leave_" + goal] > 0
        for control in ("bits", "direct")
        for goal in ("hits", "net32")
    )
    return total


if __name__ == "__main__":
    seeds = audit_seeds(MASTERS)
    o.t.setup()
    groups = y.families()
    rows, summaries = {}, {}
    for group_idx, group in enumerate(("dev", "test")):
        rows[group] = [
            run(seeds[group_idx * 4 + i], groups[group][idx])
            for i, idx in enumerate(INDEX)
        ]
        summaries[group] = summarize([row["result"] for row in rows[group]])
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summaries,
                "tol": TOL,
                "accounting": {
                    "seed_count": sum(map(len, seeds)),
                    "steps": STEPS,
                    "batch": BATCH,
                    "coefficients": {"writer": 72, "first": 240, "second": 640},
                    "teacher_history": 2048,
                    "teacher_selection": 1024,
                    "fee32": FEE,
                    "note": "net32 = 32 * hits - 2 * positive. fixed/lost and leave-one gains favor split. Second imitation is conditional on the policy's paid (a,z). Each environment copy reveals only the selected checks. Networks and wires vary together.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
