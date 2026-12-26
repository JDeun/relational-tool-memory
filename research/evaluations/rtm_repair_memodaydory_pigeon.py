"""PIGEON. Track a single overwritten entry through a layer-zero recurrence."""

import json
import math
from collections import Counter

import rtm_repair_memodaydory_grouse as g
import rtm_repair_memodaydory_slate as slate
import torch

SEEDS = tuple(range(1860101, 1860107))
LAGS = (1, 3, 6, 12)
TOL = 1e-10
INDEX = torch.arange(24)
HEAD = INDEX // 6
ROW = (INDEX // 2) % 3
COLUMN = INDEX % 2
METHODS = ("unadjusted", "fixed", "projected", "vector")


def start(state):
    if state.shape[1:] != (4, 3, 2):
        raise ValueError("expected four 3-by-2 value heads")
    # Axis 1 indexes independent runs. Each run changes just one element.
    basis = torch.eye(24, dtype=state.dtype).reshape(24, 4, 3, 2)
    written = state[:, None] + basis
    vector = torch.eye(3, dtype=state.dtype)[ROW].expand(len(state), -1, -1)
    scalar = state.new_ones(len(state), 24)
    return written, vector, scalar


def transport(vector, scalar, decay, beta, key):
    factor = decay.exp()[:, HEAD]
    v = vector * factor[..., None]
    s = scalar * factor
    for k, b in zip(key.unbind(1), beta.reshape(key.shape[:-1]).unbind(1), strict=True):
        k, b = k[:, HEAD], b[:, HEAD]
        v = v - k * (b * (k * v).sum(-1))[..., None]
        # Retain only the original coordinate after each innovation.
        s = s * (1 - b * k[:, INDEX, ROW].square())
    return v, s


def read(states, q):
    # [row, run, value head, key, value] and one shared query per row.
    return (states * q[:, None, :, :, None]).sum(-2) / math.sqrt(3)


def recover(written, vector, scalar, q):
    raw = read(written, q)
    out = {"unadjusted": (written, raw)}
    axis = torch.eye(3, dtype=written.dtype)[ROW]
    for name, effect in (
        ("fixed", scalar[..., None] * axis),
        ("projected", vector[:, INDEX, ROW, None] * axis),
        ("vector", vector),
    ):
        restored = written.clone()
        restored.transpose(-1, -2)[:, INDEX, HEAD, COLUMN] -= effect
        # Correct the read independently of the full-state restoration.
        adjusted = raw.clone()
        adjusted[:, INDEX, HEAD, COLUMN] -= (q[:, HEAD] * effect).sum(-1) / math.sqrt(3)
        out[name] = restored, adjusted
    return out


def advance_runs(states, decay, beta, key, value):
    def tile(x):
        return x.repeat_interleave(states.shape[1], dim=0)

    result = slate.advance(
        states.flatten(0, 1), tile(decay), tile(beta), tile(key), tile(value)
    )
    return result.reshape_as(states)


def score(paths, reference, q):
    expected = read(reference[:, None], q)
    # Only scoring uses the unedited state and its read.
    delta = paths["unadjusted"][0] - reference[:, None]
    column = delta.transpose(-1, -2)[:, INDEX, HEAD, COLUMN]
    count = (column.abs() > TOL).sum(-1)
    outside = delta.clone()
    outside.transpose(-1, -2)[:, INDEX, HEAD, COLUMN] = 0
    result = {
        "rows": count.numel(),
        "spread": [int((count == j).sum()) for j in range(4)],
        "off_original": int((count > (column[:, INDEX, ROW].abs() > TOL).long()).sum()),
        "outside_column_max": float(outside.abs().max()),
    }
    for name, (z, r) in paths.items():
        errors = {}
        for key, diff in (("state", z - reference[:, None]), ("read", r - expected)):
            e = diff.abs().flatten(2).amax(-1)
            if not bool(torch.isfinite(e).all()):
                raise ArithmeticError("nonfinite error")
            errors[f"{key}_max"] = float(e.max())
            errors[f"{key}_failures"] = int((e > TOL).sum())
            errors[f"{key}_by_coordinate"] = (e > TOL).sum(0).tolist()
        result[name] = errors
    return result


@torch.no_grad()
def audit(seed):
    stack = g.k.t.make(seed)
    net = stack.nets[0]
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    prefix = torch.arange(16, 32).repeat_interleave(4)
    n = len(prefix)
    rng = torch.Generator(device="cpu").manual_seed(seed + 500)
    words = torch.randint(0, 13, (n, max(LAGS)), generator=rng)
    initial = g.k.t.expand(stack.prev[0], n)
    cache, _, _ = g.k.g.project(net, initial, embed[prefix], Counter())
    tail, reference = cache
    written, vector, scalar = start(cache.state)
    results = {}
    for lag, ids in enumerate(words.unbind(1), 1):
        # Layer-zero input and convolution history do not depend on the write.
        _, packed, decay, beta = slate.cache._project(net, embed[ids])
        window = torch.cat((tail, packed[:, None]), 1)
        value, key, query = slate.cache._parts(net, window.transpose(1, 2))
        tail = window[:, 1:].clone()
        written = advance_runs(written, decay, beta, key, value)
        vector, scalar = transport(vector, scalar, decay, beta, key)
        reference = slate.advance(reference, decay, beta, key, value)
        if lag in LAGS:
            q = slate.unit(query).repeat_interleave(4 // query.size(1), dim=1)
            paths = recover(written, vector, scalar, q)
            results[lag] = score(paths, reference, q)
    return {"seed": seed, "lags": results}


def combine(rows):
    result = {
        "rows": sum(r["rows"] for r in rows),
        "spread": [sum(r["spread"][j] for r in rows) for j in range(4)],
        "off_original": sum(r["off_original"] for r in rows),
        "outside_column_max": max(r["outside_column_max"] for r in rows),
    }
    for name in METHODS:
        data = {}
        for key in rows[0][name]:
            values = [row[name][key] for row in rows]
            if key.endswith("_by_coordinate"):
                data[key] = [sum(t) for t in zip(*values, strict=True)]
            elif key.endswith("_max"):
                data[key] = max(values)
            else:
                data[key] = sum(values)
        result[name] = data
    return result


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "cases": cases,
        "summary": {lag: combine([r["lags"][lag] for r in cases]) for lag in LAGS},
        "tolerance": TOL,
        "spread_bins": [0, 1, 2, 3],
        "coordinate_order": "Head, key row, value column. Column varies fastest.",
        "scope": "One unit change per run. Fixed uses one scalar after each update. Projected keeps only the original component of the propagated vector at read time. Vector needs three scalars. No downstream layers.",
    }


if __name__ == "__main__":
    g.k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
