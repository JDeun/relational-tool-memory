"""WRASSE. Write a two-entry conditional plan to one native value column.

Two possible *tokens* are projected after choosing a, before receiving z.
Neither is a purchased observation. The chosen action reads the ordinary
raw product directly, including interference from the pre-existing column.
"""

import json
import math
from copy import deepcopy
from typing import NamedTuple

import rtm_repair_memodaydory_oyster as y
import rtm_repair_memodaydory_squid as s
import torch
from torch.nn import functional as F

o = s.o
MASTERS = tuple(2107001 + 100 * j for j in range(8))
COEFF = (16, 3, 9, 2)
INDEX = (0, 3, 5, 6)
HEAD = 1
TOL = 1e-8
MODES = ("fp64", "fp16", "bf16", "cap32")


def audit_seeds(masters):
    rows = [
        {k: v + i for i, k in enumerate(("network", "history", "test", "prefix"))}
        for v in masters
    ]
    flat = [v for row in rows for v in row.values()]
    if len(flat) != len(set(flat)) or not all(2107001 <= v <= 2107999 for v in flat):
        raise ValueError("seed collision or out of range")
    return rows


def plan(rule, r):
    a = rule.first * r[:, 2]
    route = o.token(a, -torch.ones_like(a)) - 12
    routes = torch.stack((route, route + 1), 1)
    return a, r.gather(1, rule.source[routes]) * rule.polarity[routes]


def future(net, tail, a):
    axes = []
    for z in (-torch.ones_like(a), torch.ones_like(a)):
        x = net.w["model.embed_tokens.weight"][o.token(a, z)]
        _, p, d, beta = o.g.cache._project(net, x)
        window = torch.cat((tail, p[:, None]), 1)
        _, k, q = o.g.cache._parts(net, window.transpose(1, 2))
        q = o.g.s.unit(q).repeat_interleave(k.size(2) // q.size(1), 1)
        step = o.Terms(None, q, None, d, beta.reshape(*k.shape[:-1]), k)
        axes.append(o.reverse(step, q / math.sqrt(q.size(-1)))[:, HEAD])
    return torch.stack(axes, 1)


class Solution(NamedTuple):
    delta: torch.Tensor
    condition: torch.Tensor
    valid: torch.Tensor


def finite(v):
    return torch.isfinite(v).reshape(len(v), -1).all(1)


def solve(q, axes, targets):
    # Build an orthonormal basis of q-perp and solve there, with no ridge.
    normal = F.normalize(q, dim=-1)
    e = F.one_hot(normal.abs().argmin(-1), 3).to(q.dtype)
    u = F.normalize(e - normal * (e * normal).sum(1, keepdim=True), dim=1)
    basis = torch.stack((u, torch.linalg.cross(normal, u)), 2)
    matrix = axes @ basis
    valid = finite(matrix) & finite(targets) & (q.norm(dim=1) > 0)
    matrix = torch.where(valid[:, None, None], matrix, torch.eye(2, dtype=q.dtype))
    sv = torch.linalg.svdvals(matrix)
    condition = sv[:, 0] / sv[:, 1]
    coeff, info = torch.linalg.solve_ex(matrix, targets.to(q.dtype).unsqueeze(-1))
    delta = (basis @ coeff).squeeze(-1)
    valid &= (
        (info == 0)
        & (sv[:, 1] > 2 * torch.finfo(q.dtype).eps * sv[:, 0])
        & finite(delta)
        & torch.isfinite(condition)
        & torch.isfinite(delta.norm(dim=1))
    )
    return Solution(
        torch.where(valid[:, None], delta, 0), torch.where(valid, condition, 0), valid
    )


def store(lower, sol, mode):
    old = lower.cache.state
    base = old[:, HEAD, :, 0]
    delta = sol.delta
    if mode == "cap32":
        delta = delta * (32 / delta.norm(dim=1, keepdim=True).clamp_min(32))
    dtype = {
        "fp64": o.DT,
        "cap32": o.DT,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[mode]
    saved = (base + delta).to(dtype).to(o.DT)
    ok = sol.valid & finite(saved) & finite(saved - base)
    # Invalid rows remain unchanged and are never eligible for success.
    physical = old.clone()
    physical[:, HEAD, :, 0] = torch.where(ok[:, None], saved, base)
    changed = lower._replace(cache=lower.cache._replace(state=physical))
    return changed, physical - old, ok


def step2(stack, state, a, z):
    lo, *upper = state.caches
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.token(a, z)]
    lower = o.project(stack.nets[0], lo, x)
    delta = None if state.residual is None else o.transport(lower, state.residual)
    return s.advance(stack, upper, x, lower, delta, delta is not None)


def healthy(record):
    values = list(record[1:]) + [v for cache in o.logical(record.next) for v in cache]
    return torch.stack([finite(v) for v in values]).all(0)


def selected(env, a, b, mask):
    """Within the environment, score only purchased actions on eligible rows."""
    out = torch.zeros_like(a)
    if mask.any():
        sub = env._replace(
            r=env.r[mask], signal=env.signal[mask], uniform=env.uniform[mask]
        )
        out[mask] = sub.finish(a[mask], b[mask])
    return out


def rollout(stack, upper, x, lower, delta, a, env, ok):
    first = s.advance(stack, upper, x, lower, delta, delta is not None)
    z = env.ask(a)
    second = step2(stack, first.next, a, z)
    valid = ok & healthy(first) & healthy(second)
    # No conditional plan, side bits or baseline subtraction in the policy.
    b = torch.where(valid, o.b.classify(second.logit[:, HEAD, 0]), 0)
    obs = o.Observation(a, z, b, selected(env, a, b, valid))
    return obs, (first, second), valid


def error(a, b, mask):
    if not mask.any():
        return {"maximum": 0.0, "changed": 0}
    return o.error(a[mask], b[mask])


def compare(left, right, mask):
    fields = {
        "raw": (left.logit, right.logit),
        "h1": (left.h1, right.h1),
        "h3": (left.h3, right.h3),
        "h4": (left.h4, right.h4),
    }
    for h, x, other in zip(
        o.t.SITES, o.logical(left.next), o.logical(right.next), strict=True
    ):
        fields[f"matrix{h}"] = (x.state, other.state)
        fields[f"tail{h}"] = (x.tail, other.tail)
    return {k: error(a, b, mask) for k, (a, b) in fields.items()}


def stats(x):
    return {"sum": float(x.sum()), "maximum": float(x.max()) if len(x) else 0.0}


def trial(stack, upper, x, lower, sol, mode, a, env, reference, clean):
    written, delta, ok = store(lower, sol, mode)
    obs, actual, valid = rollout(stack, upper, x, written, None, a, deepcopy(env), ok)
    other, expanded, again = rollout(
        stack, upper, x, lower, delta, a, deepcopy(env), ok
    )
    same = valid & again
    exact = [
        compare(left, right, same) for left, right in zip(actual, expanded, strict=True)
    ]
    grades = s.grade(obs, reference)
    # An abstention is not an imitation or a hit. Its first charge still applies.
    grades["first"] = int(((obs.a == reference.a) & valid).sum())
    grades["lost"] = int((valid & (reference.y == 1) & (obs.y != 1)).sum())
    grades["deferred_hits"] = int((~valid & (reference.y == 1)).sum())
    additional = actual[1].logit[:, HEAD, 0] - clean[1].logit[:, HEAD, 0]
    return (obs, actual, valid), {
        "metrics": grades,
        "valid": int(valid.sum()),
        "invalid": int((~valid).sum()),
        "cast_invalid": int((sol.valid & ~ok).sum()),
        "runtime_invalid": int((ok & ~valid).sum()),
        "second_tests": int(valid.sum()),
        "norm": stats(delta[:, HEAD, :, 0][valid].norm(dim=1)),
        "increment_error": error(additional, reference.b, valid),
        "first": compare(actual[0], clean[0], valid),
        "second": compare(actual[1], clean[1], valid),
        "exact_maximum": max(v["maximum"] for d in exact for v in d.values()),
        "compared": int(same.sum()),
        "mismatch": {
            k: int((v != w).sum())
            for k, v, w in zip(o.Observation._fields, obs, other, strict=True)
        },
    }


def paired(path, fp64):
    obs, records, valid = path
    ref, baseline, ok = fp64
    common = valid & ok
    return {
        "compared": int(common.sum()),
        "choice_changes": int((common & (obs.b != ref.b)).sum()),
        "fixed": int((common & (obs.y == 1) & (ref.y != 1)).sum()),
        "lost": int((common & (obs.y != 1) & (ref.y == 1)).sum()),
        "first_raw": error(records[0].logit, baseline[0].logit, common),
        "second_raw": error(records[1].logit, baseline[1].logit, common),
    }


@torch.no_grad()
def evaluate(stack, rule, r, env, seed):
    n = len(r)
    prefix = 24 + torch.randint(4, (n,), generator=torch.Generator().manual_seed(seed))
    lo, *upper = o.setup(stack, o.Inputs(prefix, None))
    x = stack.ctx.net.w["model.embed_tokens.weight"][o.decision_token(n)]
    lower = o.project(stack.nets[0], lo, x)
    a, target = plan(rule, r)
    axes = future(stack.nets[0], lower.cache.tail, a)
    sol = solve(lower.q[:, HEAD], axes, target)
    reference = s.direct(rule, r, deepcopy(env))
    if not torch.equal(reference.b, target[torch.arange(n), (reference.z > 0).long()]):
        raise AssertionError("two-bit rule differs from condition table")
    # Same paid (a,z) for a diagnostic clean cache, never a new observation.
    first = s.advance(stack, upper, x, lower, None, False)
    clean = first, step2(stack, first.next, reference.a, reference.z)
    norm = sol.delta.norm(dim=1)
    results = {}
    fp64, results["fp64"] = trial(
        stack, upper, x, lower, sol, "fp64", a, env, reference, clean
    )
    for mode in MODES[1:]:
        actual, results[mode] = trial(
            stack, upper, x, lower, sol, mode, a, env, reference, clean
        )
        results[mode]["vs_fp64"] = paired(actual, fp64)
    return {
        "events": n,
        "invalid_solve": int((~sol.valid).sum()),
        "condition": stats(sol.condition[sol.valid]),
        "requested_norm": stats(norm[sol.valid]),
        "above32": int((norm > 32).sum()),
        "teacher": s.grade(reference, reference),
        "results": results,
    }


def run(seeds, wire):
    stack = o.t.make(seeds["network"])
    rule = s.estimate(y.history(seeds["history"], 4096, wire, COEFF))
    r, env = y.draw(seeds["test"], 512, wire, COEFF)
    result = evaluate(stack, rule, r, env, seeds["prefix"])
    return {
        "seeds": seeds,
        "wire": wire,
        "rule": [rule.first, rule.source.tolist(), rule.polarity.tolist()],
        "valid": {k: v["valid"] for k, v in result["results"].items()},
        "metrics": {k: v["metrics"] for k, v in result["results"].items()},
        "teacher": result["teacher"],
    }, result


def summarize(rows):
    total = s.summarize(rows)
    for stats in total["results"].values():
        stats["expanded_ok"] &= stats["compared"] == total["events"]
    return total


if __name__ == "__main__":
    table = audit_seeds(MASTERS)
    o.t.setup()
    groups = y.families()
    rows, summary = {}, {}
    for j, group in enumerate(("dev", "test")):
        batch = [run(table[4 * j + i], groups[group][k]) for i, k in enumerate(INDEX)]
        rows[group] = [entry for entry, _ in batch]
        summary[group] = summarize([r for _, r in batch])
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summary,
                "tol": TOL,
                "accounting": {
                    "seed_count": sum(map(len, table)),
                    "fee32": s.FEE,
                    "head": HEAD,
                    "column": 0,
                    "singular": "Rank below two at 2*eps*sigma_max, failed solve or nonfinite values.",
                    "note": "Two computed decisions, two prospective layer-0 projections and adjoints, one 2 by 2 solve per event. Reused across independent storage variants. Only the written three cells are rounded once. cap32 uses FP64. The homogeneous comparator transports the actual committed difference. External retains two logical bits. Exact errors include both ordinary products and all caches. Norm and condition use Euclidean and spectral norms.",
                    "metrics": "net32 = 32*hits - 2*positive. Unavailable rows have zero hits and no second purchase. lost counts completed cases only. first and second compare with unchanged state on the same paid tokens. increment_error measures actual additional selected product versus intended unit sign.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
