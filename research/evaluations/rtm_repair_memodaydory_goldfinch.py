"""GOLDFINCH. Conceal a protected sign from the present layer-zero query."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_toucan as t
import torch

k = t.k
SEEDS = tuple(range(1862101, 1862107))
LAGS = (0, 1, 3, 6, 12, 18)
MODES = ("none", "overwrite", "orthogonal", "regularized", "direct")
TOL = 1e-10
PENALTY = 1 / 64


def edit(state, index, signs, query, mode):
    """Write exactly the target bit; apply the correction only off axis."""
    if not 0 <= index < 24 or state.shape[1:] != (4, 3, 2):
        raise ValueError("invalid coordinate or state")
    if mode not in ("overwrite", "orthogonal", "regularized"):
        raise ValueError("invalid edit")
    h, r, col = index // 6, (index // 2) % 3, index % 2
    target = signs.to(state.dtype) * t.A
    old = state[:, h, :, col]
    delta = target - old[:, r]
    out = state.clone()
    exceptions = 0
    if mode != "overwrite":
        q = query[:, h]
        other = q.clone()
        other[:, r] = 0
        norm = other.square().sum(-1)
        denom = norm + (PENALTY if mode == "regularized" else 0)
        exceptions = int((denom == 0).sum())
        safe = torch.where(denom == 0, torch.ones_like(denom), denom)
        factor = torch.where(denom == 0, 0, -delta * q[:, r] / safe)
        out[:, h, :, col] += factor[:, None] * other
    # Assign rather than add to avoid rounding away the requested sign.
    out[:, h, r, col] = target
    change = out[:, h, :, col] - old
    return out, {
        "writes": len(signs),
        "exceptions": exceptions,
        "changed_coordinates": int((change != 0).sum()),
        "edit_sq": float(change.square().sum()),
        "edit_max_abs": float(change.abs().max()),
    }


class Frame(NamedTuple):
    prediction: torch.Tensor
    raw: torch.Tensor
    output: torch.Tensor
    before_raw: torch.Tensor
    before_output: torch.Tensor
    costs: dict


def stream(stack, ids, head, index, mode):
    if mode not in MODES:
        raise ValueError("unknown method")
    net = stack.nets[0]
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    calls = Counter()
    prev = k.t.expand(stack.prev[0], len(ids))
    prev, _, _ = k.g.project(net, prev, embed[ids[:, 0]], calls)
    for lag, word in enumerate(ids[:, 1:].T):
        x = embed[word]
        if mode == "direct" and lag == 0:
            bit = x @ head >= 0
        writing = mode not in ("none", "direct")
        if writing:
            # Following steps use only the coordinate before the update.
            s = t.sign(prev.state.flatten(1)[:, index] if lag else x @ head)
        cache, u, q = k.g.project(net, prev, x, calls)
        query = k.g.s.unit(q).repeat_interleave(cache.state.size(1) // q.size(1), 1)
        before_raw, _ = k.g.o.read(cache.state, query, None, "clean")
        before_output = k.g.emit(net, 0, x, u, q, cache.state, calls)
        if writing:
            changed, costs = edit(cache.state, index, s, query, mode)
            cache = cache._replace(state=changed)
            raw, _ = k.g.o.read(cache.state, query, None, "clean")
            output = k.g.emit(net, 0, x, u, q, cache.state, calls)
        else:
            raw, output = before_raw, before_output
            costs = {
                "writes": 0,
                "exceptions": 0,
                "changed_coordinates": 0,
                "edit_sq": 0.0,
                "edit_max_abs": 0.0,
            }
        pred = (
            bit.long() * 2 - 1
            if mode == "direct"
            else t.sign(cache.state.flatten(1)[:, index])
        )
        prev = cache
        yield Frame(pred, raw, output, before_raw, before_output, costs)


def deviation(frame, base):
    out = {}
    for key in ("raw", "output"):
        value = getattr(frame, key)
        local = value - getattr(frame, "before_" + key)
        global_error = value - getattr(base, key)
        bad = {}
        for name, d in (("local", local), ("base", global_error)):
            if not bool(torch.isfinite(d).all()):
                raise ArithmeticError("nonfinite readout")
            absolute = d.abs().flatten(1).amax(1)
            bad[name] = absolute > TOL
            prefix = name + "_" + key
            out[prefix + "_max_abs"] = float(absolute.max())
            out[prefix + "_sq"] = float(d.square().sum())
            out[prefix + "_failures"] = int(bad[name].sum())
        out[key + "_local_ok_base_failed"] = int((~bad["local"] & bad["base"]).sum())
    return out


def compare(paths, truth):
    cumulative = {m: Counter() for m in MODES}
    rows = {}
    for lag, frames in enumerate(zip(*(paths[m] for m in MODES), strict=True)):
        row = {}
        for mode, frame in zip(MODES, frames, strict=True):
            d = deviation(frame, frames[0])
            if mode == "direct" and any(d.values()):
                raise ArithmeticError("separate bit changed the computation")
            current = {**frame.costs, **d}
            total = cumulative[mode]
            for key, value in current.items():
                if key.endswith("_max_abs"):
                    total[key] = max(total[key], value)
                else:
                    total[key] += value
            if lag in LAGS:
                row[mode] = {
                    **t.accuracy(frame.prediction, truth),
                    **current,
                    **{"cumulative_" + key: val for key, val in total.items()},
                }
        if lag in LAGS:
            rows[lag] = row
    return rows


def inputs(prefixes, seed):
    return t.e.tokens(prefixes, seed, 8, 18, tuple(range(1, 13)))


@torch.no_grad()
def audit(seed):
    stack = k.t.make(seed)
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    head = t.fit_sign(embed)
    index, energies = t.choose(stack, inputs(t.e.g.TRAIN, seed + 300))
    ids = inputs(t.e.g.TEST, seed + 400)
    paths = {m: stream(stack, ids, head, index, m) for m in MODES}
    truth = torch.where(ids[:, 1] == 13, -1, 1)
    return {
        "seed": seed,
        "coordinate": index,
        "training_mean_sq": float(energies[index]),
        "lags": compare(paths, truth),
    }


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "cases": cases,
        "summary": {
            lag: {m: t.combine([c["lags"][lag][m] for c in cases]) for m in MODES}
            for lag in LAGS
        },
        "tolerance": TOL,
        "margin": t.A,
        "penalty": PENALTY,
        "scope": "Penalty on squared normalized query coordinates before division by sqrt(3). Local compares just before this write. Base compares with the never-edited run. Cumulative includes every step since lag 0. Direct uses one external bit.",
    }


if __name__ == "__main__":
    k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
