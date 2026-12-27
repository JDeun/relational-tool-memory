"""CUTTLEFISH. Carry a report through native columns without future queries.

The two proposed readers consume only ordinary cache state after the write.
The homogeneous comparator also carries a separate lower difference. SQUID's
sign-dependent controls are built only after both candidate sizes finish.
"""

import json
import math
from copy import deepcopy

import rtm_repair_memodaydory_oyster as y
import rtm_repair_memodaydory_squid as s
import torch
from torch.nn import functional as F

o = s.o
MASTERS = tuple(2105001 + 100 * j for j in range(8))
INDEX = (1, 3, 4, 6)
COEFF = (18, 3, 7, 2)
MODES = ("pair", "choice")
SIZES = (4, 32)


def audit_seeds(masters):
    roles = ("network", "history", "test", "prefix")
    rows = [{k: v + i for i, k in enumerate(roles)} for v in masters]
    flat = [v for row in rows for v in row.values()]
    if len(flat) != len(set(flat)) or not all(2105001 <= v <= 2105999 for v in flat):
        raise ValueError("seed collision or out of range")
    return rows


def current_axis(q):
    """Use only the current query on each report head."""
    normal = s.unit(q[:, 1:3])
    coordinate = F.one_hot(normal.abs().argmin(-1), 3).to(q.dtype)
    return s.unit(coordinate - normal * (normal * coordinate).sum(-1, keepdim=True))


def write(lower, reports, size, mode):
    # SQUID's c-only path performs neither future projection nor sign storage.
    delta = s.write(lower, reports, size)
    values = reports[:, :2].to(o.DT)
    if mode == "pair":
        weights = torch.stack((torch.ones_like(values), values), -1) / math.sqrt(2)
    elif mode == "choice":
        # Negative -> column 0, positive -> column 1.
        weights = F.one_hot((values > 0).long(), 2)
    else:
        raise ValueError("unknown column code")
    delta[:, 1:3] = (
        size * current_axis(lower.q)[..., None] * weights[:, :, None, :].to(o.DT)
    )
    return delta


def decode(raw, mode):
    left, right = raw.unbind(-1)
    if mode == "pair":
        return left * right
    if mode == "choice":
        return right.abs() - left.abs()
    raise ValueError("unknown column code")


def act(stack, rule, state, a, env, mode):
    """No past report, prior raw read, orientation or candidate word crosses."""
    z = env.ask(a)
    token = o.token(a, z)
    lo, *upper = state.caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][token]
    lower = o.project(stack.nets[0], lo, x)
    delta = None if state.residual is None else o.transport(lower, state.residual)
    second = s.advance(stack, upper, x, lower, delta, delta is not None)
    route = token - 12
    head = rule.source[route] + 1
    values = second.logit[torch.arange(len(a)), head]
    b = o.b.classify(rule.polarity[route] * decode(values, mode))
    return o.Observation(a, z, b, env.finish(a, b)), second


def rollout(stack, rule, upper, x, lower, delta, env, mode, expanded):
    first = s.advance(stack, upper, x, lower, delta, expanded)
    a = o.b.classify(first.logit[:, 0, 0] * rule.first)
    obs, second = act(stack, rule, first.next, a, deepcopy(env), mode)
    return obs, (first, second)


def candidates(stack, rule, upper, x, lower, r, env):
    """Complete all native and expanded runs without consulting any control."""
    runs = {}
    for size in SIZES:
        for mode in MODES:
            delta = write(lower, r, size, mode)
            args = (stack, rule, upper, x, lower, delta, env, mode)
            obs, native = rollout(*args, False)
            check, expanded = rollout(*args, True)
            diffs = [o.difference(a, b) for a, b in zip(native, expanded, strict=True)]
            runs[(mode, size)] = (
                obs,
                native[0].logit,
                {
                    "exact_maximum": max(
                        e["maximum"] for d in diffs for e in d.values()
                    ),
                    "mismatch": {
                        k: int((v != w).sum())
                        for k, v, w in zip(
                            o.Observation._fields, obs, check, strict=True
                        )
                    },
                },
            )
    return runs


@torch.no_grad()
def evaluate(stack, rule, r, env, seed):
    n = len(r)
    prefix = 24 + torch.randint(4, (n,), generator=torch.Generator().manual_seed(seed))
    lo, *upper = o.setup(stack, o.Inputs(prefix, None))
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(n)]
    lower = o.project(stack.nets[0], lo, x)
    runs = candidates(stack, rule, upper, x, lower, r, env)
    # Only now construct the two-bit policy and prospective SQUID controls.
    teacher = s.direct(rule, r, deepcopy(env))
    future = s.future_axes(stack.nets[0], lower.cache.tail)
    geometry = {
        name: s.directions(lower.q, future, name == "aligned")
        for name in ("simple", "aligned")
    }
    results = {}
    for size in SIZES:
        _, c_only = s.read(lower, s.write(lower, r, size), False)
        for name in MODES:
            obs, first, checks = runs[(name, size)]
            results[f"{name}_{size}"] = {
                "metrics": s.grade(obs, teacher),
                "first_only": o.error(first, c_only),
                **checks,
            }
        for name, g in geometry.items():
            delta = s.write(lower, r, size, g)
            results[f"{name}_{size}"] = s.trial(
                stack, rule, upper, x, lower, delta, g.signs, env, teacher, c_only
            )
    return {
        "events": n,
        "tests_per_policy": 2 * n,
        "teacher": s.grade(teacher, teacher),
        "results": results,
        "auxiliary": {
            "pair": {"future": 0, "sign_bytes": 0},
            "choice": {"future": 0, "sign_bytes": 0},
            **{
                name: {
                    "future": 4 * n,
                    "sign_bytes": g.signs.numel() * g.signs.element_size(),
                }
                for name, g in geometry.items()
            },
        },
    }


def run(seeds, wire):
    stack = o.t.make(seeds["network"])
    rule = s.estimate(y.history(seeds["history"], 4096, wire, COEFF))
    r, env = y.draw(seeds["test"], 512, wire, COEFF)
    return {
        "wire": wire,
        "seeds": seeds,
        "rule": [rule.first, rule.source.tolist(), rule.polarity.tolist()],
        "result": evaluate(stack, rule, r, env, seeds["prefix"]),
    }


def matched(summary):
    """Same method and size must match every action in both groups."""
    keys = (f"{mode}_{size}" for mode in MODES for size in SIZES)
    return [
        key
        for key in keys
        if all(
            summary[group]["results"][key]["metrics"]["both"]
            == summary[group]["events"]
            for group in ("dev", "test")
        )
    ]


if __name__ == "__main__":
    table = audit_seeds(MASTERS)
    o.t.setup()
    groups = y.families()
    rows, summary = {}, {}
    for j, group in enumerate(("dev", "test")):
        rows[group] = [
            run(table[4 * j + i], groups[group][k]) for i, k in enumerate(INDEX)
        ]
        summary[group] = s.summarize([row["result"] for row in rows[group]])
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summary,
                "matched": matched(summary),
                "tol": s.TOL,
                "accounting": {
                    "seed_count": sum(map(len, table)),
                    "fee32": s.FEE,
                    "auxiliary": "Per standalone path beyond ordinary state and visible action. Pair/choice store no auxiliary bits. Simple/aligned each require eight signs packed in one byte. The four hypothetical projections are shared only among controls. All expanded controls also carry 24 FP64 cells. The direct policy packs two logical bits in a byte. Audit traces excluded. No elapsed time or peak memory claim.",
                    "metrics": "first/second/both compare against the direct policy. fixed/lost favor internal. net32 = 32*hits - 2*positive. first_only compares raw products with c alone. Exact errors cover all raw reads, upper layers and logical caches.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
