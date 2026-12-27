"""TRIGGERFISH. Precision of online Gaussian posteriors on near-collinear inputs."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_needlefish as f
import torch

SCALES = (1, 64, 1024)
METHODS = ("recurrent", "root", "covariance")
REFERENCE = "recurrent_fp64"


def schedule(base, count=8):
    names = ("inputs", "noise", "w1", "q1", "w64", "q64", "w1024", "q1024")
    rows = [
        dict(zip(names, range(s, s + len(names)), strict=True))
        for s in range(base, base + 10 * count, 10)
    ]
    ids = [i for row in rows for i in row.values()]
    if len(ids) != len(set(ids)) or not all(base <= i < base + 1000 for i in ids):
        raise ValueError("overlapping seed schedule")
    return rows


class Data(NamedTuple):
    x: torch.Tensor
    y: torch.Tensor
    q: torch.Tensor
    target: torch.Tensor
    sigma: float


def draw(env, n, steps=16):
    # Only the primitive input and unit noise are shared across conditions.
    inputs = f.rand(f.rng(env["inputs"]), n, steps, 3)
    noise = f.rand(f.rng(env["noise"]), n, steps)
    for scale in SCALES:
        sigma = 1 / scale
        w = f.rand(f.rng(env[f"w{scale}"]), n, 3)
        random = f.rand(f.rng(env[f"q{scale}"]), n, 3)
        q = torch.stack(
            [f.AXIS.expand(n, -1), random / random.norm(dim=1, keepdim=True)], 1
        )
        x = inputs.clone()
        x[:, :, 1] = inputs[:, :, 0] + sigma * inputs[:, :, 1]
        y = f.dot(x, w[:, None]) + sigma * noise
        yield scale, Data(x, y, q, f.dot(q, w[:, None]), sigma)


def root(state, x, y, sigma):
    """Cancel the normalized key and potentially large fourth value analytically."""
    z = f.mv(state[:, :, :3], x)
    d = (sigma**2 + f.dot(z, z)).sqrt()
    increment = -f.mv(state.mT, z) / (d * (d + sigma))[:, None]
    increment[:, 3] += y / (sigma * d)
    return state + z[:, :, None] * increment[:, None, :]


def covariance(state, x, y, sigma):
    """Explicitly symmetric rank-one update, with no jitter, clipping or resets."""
    p, mean = state[:, :, :3], state[:, :, 3]
    t = f.mv(p, x)
    denom = sigma**2 + f.dot(x, t)
    new = mean + t * ((y - f.dot(x, mean)) / denom)[:, None]
    p = p - (t[:, :, None] * t[:, None, :]) / denom[:, None, None]
    return torch.cat([p, new[:, :, None]], 2), denom


def finite(a):
    return torch.isfinite(a).flatten(1).all(1)


def pd_failed(matrix):
    """Explicit three-pivot Cholesky. Nonfinite or nonpositive pivots fail."""
    a = matrix[:, 0, 0]
    l10 = matrix[:, 1, 0] / a.sqrt()
    l20 = matrix[:, 2, 0] / a.sqrt()
    b = matrix[:, 1, 1] - l10.square()
    l21 = (matrix[:, 2, 1] - l20 * l10) / b.sqrt()
    c = matrix[:, 2, 2] - l20.square() - l21.square()
    pivots = torch.stack((a, b, c), 1)
    return ~finite(matrix) | ~finite(pivots) | (pivots <= 0).any(1)


class Trace(NamedTuple):
    means: torch.Tensor
    nonfinite: torch.Tensor
    pd_fail: torch.Tensor
    wide_fail: torch.Tensor
    invalid_denom: torch.Tensor
    state_bytes: int


def run(data, method, storage):
    """Only the 3x4 state is rounded at each step. Diagnostics cannot modify it."""
    if method not in METHODS or storage not in (
        torch.float64,
        torch.float32,
        torch.bfloat16,
    ):
        raise ValueError("method or precision")
    dtype = torch.float64 if storage == torch.float64 else torch.float32
    n = len(data.x)
    stored = f.init(n).to(storage)
    history = []
    for x, y in zip(
        data.x.to(dtype).unbind(1), data.y.to(dtype).unbind(1), strict=True
    ):
        state = stored.to(dtype)
        bad = torch.zeros(n, dtype=torch.bool)
        if method == "covariance":
            state, denom = covariance(state, x, y, data.sigma)
            bad = ~torch.isfinite(denom) | (denom <= 0)
        elif method == "root":
            state = root(state, x, y, data.sigma)
        else:
            state = f.observe(state, x, y, data.sigma)
        if state.dtype != dtype:
            raise ArithmeticError("unintended promotion")
        stored = state.to(storage)
        actual = stored.to(dtype)
        if method == "covariance":
            p, mean = actual[:, :, :3], actual[:, :, 3]
            wide = p.double()
        else:
            mean, p = f.decode(actual)
            wide = f.decode(stored.double())[1]
        invalid = ~(finite(actual) & finite(mean) & finite(p))
        history.append((mean, invalid, p, wide, bad))
    means, invalid, p, wide, bad = (
        torch.stack(values, 1) for values in zip(*history, strict=True)
    )
    # Batch the diagnostic decompositions outside the update loop.
    fail = pd_failed(p.flatten(0, 1)).view(n, -1)
    wide_fail = pd_failed(wide.flatten(0, 1)).view(n, -1)
    return Trace(
        means,
        invalid,
        fail,
        wide_fail,
        bad,
        stored[0].numel() * stored.element_size(),
    )


def answers(trace, q):
    mean = trace.means[:, -1]
    return f.dot(mean[:, None], q.to(mean.dtype))


def maxima(err):
    valid = torch.isfinite(err)
    high = float(err[valid].max()) if valid.any() else None
    return {
        "max_abs": high if valid.all() else None,
        "max_finite": high,
        "nonfinite_components": int((~valid).sum()),
    }


def grade(data, candidate, reference):
    y = answers(candidate, data.q)
    ref = answers(reference, data.q)
    truth = data.target
    diff = (candidate.means.double() - reference.means.double()).abs()
    unstable = (
        candidate.nonfinite
        | candidate.pd_fail
        | candidate.wide_fail
        | candidate.invalid_denom
    ).any(1)
    stats = {
        "tools": len(y),
        "state_bytes": candidate.state_bytes,
        "unstable_tools": int(unstable.sum()),
    }
    for name in ("nonfinite", "pd_fail", "wide_fail", "invalid_denom"):
        mask = getattr(candidate, name)
        stats[name + "_tools"] = int(mask.any(1).sum())
        stats[name + "_steps"] = int(mask.sum())
        stats[name + "_final"] = int(mask[:, -1].sum())
    for label, err in (("all", diff), ("last", diff[:, -1])):
        stats.update({label + "_" + k: v for k, v in maxima(err).items()})
    valid = torch.isfinite(y)
    comparable = valid & torch.isfinite(ref)
    correct = valid & ((y >= 0) == (truth >= 0))
    mismatch = comparable & ((y >= 0) != (ref >= 0))
    for j, name in enumerate(("axis", "random")):
        stats[name + "_invalid"] = int((~valid[:, j]).sum())
        stats[name + "_uncomparable"] = int((~comparable[:, j]).sum())
        stats[name + "_different"] = int(mismatch[:, j].sum())
        stats[name + "_hit"] = int(correct[:, j].sum())
        stats[name + "_stable_hit"] = int((correct[:, j] & ~unstable).sum())
    stats["pair_hit"] = int(correct.all(1).sum())
    stats["pair_stable_hit"] = int((correct.all(1) & ~unstable).sum())
    return stats


def compare(data):
    ref = run(data, "recurrent", torch.float64)
    rows = {REFERENCE: grade(data, ref, ref)}
    for label, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        for method in METHODS:
            rows[f"{method}_{label}"] = grade(data, run(data, method, dtype), ref)
    return rows


def pool(rows):
    totals = {}
    for method in rows[0]:
        stats = {}
        for key in rows[0][method]:
            vals = [row[method][key] for row in rows]
            if key == "state_bytes":
                if len(set(vals)) != 1:
                    raise ArithmeticError("inconsistent logical payload")
                stats[key] = vals[0]
            elif key.endswith("_max_abs"):
                stats[key] = None if None in vals else max(vals)
            elif key.endswith("_max_finite"):
                stats[key] = max((v for v in vals if v is not None), default=None)
            else:
                stats[key] = sum(vals)
        totals[method] = stats
    return totals


def study(envs, n=128):
    groups = {str(i): [] for i in SCALES}
    for env in envs:
        for scale, data in draw(env, n):
            groups[str(scale)].append(compare(data))
    return {
        "seeds": envs,
        "rows": groups,
        "summary": {key: pool(rows) for key, rows in groups.items()},
        "note": "Group labels are inverse delta and inverse sigma. Only raw inputs and unit noise are paired across groups. Coefficients and random queries are fresh. FP64 recurrent reference. BF16 stores only the state between steps with FP32 arithmetic. All paths store 12 scalars per tool, excluding temporaries and audit traces. PD failure includes nonfinite covariance or failed Cholesky in arithmetic precision. Wide failure repeats the reconstruction and Cholesky in FP64 from the same stored values. Steps count tool-updates. Invalid denominators apply to explicit covariance. Maxima are componentwise absolute mean differences, null if nonfinite, with finite maxima separately. Zero scores are positive. Invalid predictions receive no hit. Different counts only finite comparisons with uncomparable separately. Stable hits additionally require no failures at any step. All tools remain in the denominator.",
    }


if __name__ == "__main__":
    f.o.t.setup()
    print(
        json.dumps(
            study(schedule(2503001)),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
