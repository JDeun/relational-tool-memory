"""SAWFISH. Separate mean storage and common sum/difference preprocessing."""

import json
import math
from itertools import product

import rtm_repair_memodaydory_triggerfish as t
import torch

f = t.f
SCALES = (32, 512)
METHODS = ("recurrent", "root", "mean")
COORDS = ("original", "rotated")
STORAGE = {
    "fp32": (torch.float32, torch.float32),
    "bf16": (torch.bfloat16, torch.bfloat16),
    "mixed": (torch.bfloat16, torch.float32),
}
BASE = "recurrent_original_bf16"
FOCUS = "mean_rotated_bf16"


def schedule(base, count=8):
    names = ("inputs", "noise", "w32", "q32", "w512", "q512")
    rows = [
        dict(zip(names, range(s, s + len(names)), strict=True))
        for s in range(base, base + count * 10, 10)
    ]
    flat = [v for row in rows for v in row.values()]
    if len(set(flat)) != len(flat) or not all(base <= v < base + 1000 for v in flat):
        raise ValueError("seed overlap")
    return rows


def draw(env, scale, n, steps):
    """Draw in the original coordinates. Only primitive x and noise are paired."""
    sigma = 1 / scale
    x = f.rand(f.rng(env["inputs"]), n, steps, 3)
    noise = f.rand(f.rng(env["noise"]), n, steps)
    w = f.rand(f.rng(env[f"w{scale}"]), n, 3)
    q = f.rand(f.rng(env[f"q{scale}"]), n, 3)
    x[:, :, 1] = x[:, :, 0] + sigma * x[:, :, 1]
    q = torch.stack((f.AXIS.expand(n, -1), q / q.norm(dim=1, keepdim=True)), 1)
    y = f.dot(x, w[:, None]) + sigma * noise
    return t.Data(x, y, q, f.dot(q, w[:, None]), sigma)


def batch(rows, scale, n=128, steps=20):
    # Environments are independent blocks. All tools are updated in parallel.
    chunks = [draw(row, scale, n, steps) for row in rows]
    return t.Data(*(torch.cat([r[i] for r in chunks]) for i in range(4)), 1 / scale)


def rotate(x):
    """Orthonormal and self-inverse, computed at the input tensor's precision."""
    a, b, c = x.unbind(-1)
    return torch.stack(((a + b) / math.sqrt(2), (a - b) / math.sqrt(2), c), -1)


def update_mean(state, x, y, sigma):
    """The mean uses the old Lz. Only the factor enters the recurrent operation."""
    lt, mean = state[:, :, :3], state[:, :, 3]
    z = f.mv(lt, x)
    px = f.mv(lt.mT, z)
    denom = sigma**2 + f.dot(z, z)
    new_mean = mean + px * ((y - f.dot(x, mean)) / denom)[:, None]
    radius = z.norm(dim=-1)
    d = (sigma**2 + radius.square()).sqrt()
    beta = radius.square() / (d * (d + sigma))
    k = z / torch.where(radius > 0, radius, 1)[:, None]
    n = len(x)
    updated = f.o.g.s.advance(
        lt[:, None],
        state.new_zeros(n, 1),
        beta[:, None],
        k[:, None, None],
        state.new_zeros(n, 1, 1, 3),
    )
    return torch.cat((updated[:, 0], new_mean[:, :, None]), 2)


def store(state, storage):
    a, b = STORAGE[storage]
    return state[:, :, :3].to(a).contiguous(), state[:, :, 3:].to(b).contiguous()


def restore(stored):
    return torch.cat([part.float() for part in stored], 2)


def trace(x, y, sigma, method, storage):
    step = {"recurrent": f.observe, "root": t.root, "mean": update_mean}[method]
    n = len(x)
    stored = store(f.init(n), storage)
    states = []
    for u, v in zip(x.unbind(1), y.unbind(1), strict=True):
        nxt = step(restore(stored), u, v, sigma)
        if nxt.dtype != torch.float32:
            raise ArithmeticError("unexpected promotion")
        stored = store(nxt, storage)
        states.append(restore(stored))
    # Diagnostics see only the rounded state. Nothing here feeds the next step.
    flat = torch.stack(states, 1).flatten(0, 1)
    lt = flat[:, :, :3]
    mean = flat[:, :, 3] if method == "mean" else f.mv(lt.mT, flat[:, :, 3])
    p = lt.mT @ lt
    wide = lt.double()
    invalid = ~(t.finite(flat) & t.finite(mean) & t.finite(p))
    return t.Trace(
        mean.reshape(n, -1, 3),
        invalid.view(n, -1),
        t.pd_failed(p).view(n, -1),
        t.pd_failed(wide.mT @ wide).view(n, -1),
        torch.zeros(n, x.shape[1], dtype=torch.bool),
        sum(a[0].numel() * a.element_size() for a in stored),
    )


def grade(candidate, q, reference, data, rotated, per_env):
    """Predictions use the transformed query. Undo rotation only for diagnostics."""
    scores = t.answers(candidate, q)
    ref = t.answers(reference, data.q)
    valid = torch.isfinite(scores)
    comparable = valid & torch.isfinite(ref)
    mismatch = comparable & ((scores >= 0) != (ref >= 0))
    errors = mismatch | ~comparable
    hits = valid & ((scores >= 0) == (data.target >= 0))
    joint = hits.all(1)
    mean = candidate.means.double()
    if rotated:
        mean = rotate(mean)
    diff = (mean - reference.means).abs()
    unstable = (candidate.nonfinite | candidate.pd_fail | candidate.wide_fail).any(1)
    stats = {
        "tools": len(scores),
        "state_bytes": candidate.state_bytes,
        "unstable_tools": int(unstable.sum()),
        "different": int(mismatch.sum()),
        "errors": int(errors.sum()),
        "errors_any": int(errors.any(1).sum()),
        "pair_hit": int(joint.sum()),
        "pair_stable_hit": int((joint & ~unstable).sum()),
        "errors_by_environment": errors.reshape(-1, per_env, 2).sum((1, 2)).tolist(),
        "pairs_by_environment": joint.reshape(-1, per_env).sum(1).tolist(),
    }
    for name in ("nonfinite", "pd_fail", "wide_fail"):
        failure = getattr(candidate, name)
        stats[name + "_tools"] = int(failure.any(1).sum())
        stats[name + "_steps"] = int(failure.sum())
        stats[name + "_final"] = int(failure[:, -1].sum())
    for label, err in (("all", diff), ("last", diff[:, -1])):
        stats.update({label + "_" + k: v for k, v in t.maxima(err).items()})
    for j, tag in enumerate(("axis", "random")):
        stats[tag + "_invalid"] = int((~valid[:, j]).sum())
        stats[tag + "_uncomparable"] = int((~comparable[:, j]).sum())
        stats[tag + "_different"] = int(mismatch[:, j].sum())
        stats[tag + "_errors"] = int(errors[:, j].sum())
        stats[tag + "_hit"] = int(hits[:, j].sum())
        stats[tag + "_stable_hit"] = int((hits[:, j] & ~unstable).sum())
    return stats


def contrast(focus, other):
    errors_saved = other["errors"] - focus["errors"]
    pair_gain = focus["pair_hit"] - other["pair_hit"]
    return {
        "errors_saved": errors_saved,
        "pair_gain": pair_gain,
        "fewer_errors_each": all(
            focus[k] < other[k] for k in ("axis_errors", "random_errors")
        ),
        "passed": errors_saved > 0 and pair_gain > 0,
    }


def compare(data, per_env):
    ref = t.run(data, "recurrent", torch.float64)
    scores = {"recurrent_original_fp64": grade(ref, data.q, ref, data, False, per_env)}
    for coord in COORDS:
        x, q = data.x.float(), data.q.float()
        rotated = coord == "rotated"
        if rotated:
            x, q = rotate(x), rotate(q)
        y = data.y.float()
        for method, storage in product(METHODS, STORAGE):
            candidate = trace(x, y, data.sigma, method, storage)
            scores[f"{method}_{coord}_{storage}"] = grade(
                candidate, q, ref, data, rotated, per_env
            )
    return {
        "scores": scores,
        "registered": contrast(scores[FOCUS], scores[BASE]),
        "same_coordinates": {
            k: contrast(scores[FOCUS], scores[k])
            for k in ("recurrent_rotated_bf16", "root_rotated_bf16")
        },
    }


def study(envs):
    groups = {str(scale): compare(batch(envs, scale), 128) for scale in SCALES}
    return {
        "groups": groups,
        "passed": all(group["registered"]["passed"] for group in groups.values()),
        "focus": FOCUS,
        "baseline": BASE,
        "seeds": envs,
        "note": "Group names are inverse delta and sigma. Only raw inputs and unit noise are paired across groups. Sum/difference uses prior knowledge of the correlated axes. Compute and rotate in FP32. Invert FP64 for mean diagnostics only. Mixed stores nine BF16 factor values and three FP32 values. Logical bytes exclude transient and diagnostic storage. Compare signs to recurrent original FP64 with positive ties. Different counts finite mismatches. Errors count both questions, including uncomparable scores. Errors_any counts tools with one or more. Nonfinite scores never hit. Stable hits also require finite states and successful covariance Cholesky after every update in arithmetic and widened storage precision. Null maximum indicates a nonfinite component. All tools are retained. Passing compares the specified baseline only.",
    }


if __name__ == "__main__":
    f.o.t.setup()
    print(
        json.dumps(
            study(schedule(2506001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
