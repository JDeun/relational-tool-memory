"""FINFOOT. Remove the affine offset accumulated after the signal leaves the taps."""

import json
from collections import Counter

import rtm_repair_memodaydory_grouse as g
import rtm_repair_memodaydory_slate as slate
import torch

SEEDS = tuple(range(1855101, 1855107))
LAGS = (3, 6, 12, 18)
REPEATS = 12
METHODS = ("raw", "offset", "removed", "unit", "direct", "direct_unit")
CHECKS = (("removed", "direct"), ("unit", "direct_unit"))


def linear(state, decay, beta, key):
    """Apply the homogeneous part to a running copy of the lag-three state."""
    z = state * decay.exp()[..., None, None]
    gates = beta.reshape(*key.shape[:-1], 1)
    for k, b in zip(key.unbind(1), gates.unbind(1), strict=True):
        projected = (k[..., None] * z).sum(-2)
        z = z - k[..., None] * (b * projected).unsqueeze(-2)
    return z


def normalize(z):
    length = z.norm(dim=(-2, -1), keepdim=True)
    return z / torch.where(length == 0, torch.ones_like(length), length)


def advance(net, prev, word, offset, direct):
    # All three paths share projections, convolution history, keys and gates.
    _, packed, decay, beta = slate.cache._project(net, word)
    window = torch.cat((prev.tail, packed[:, None]), 1)
    value, key, _ = slate.cache._parts(net, window.transpose(1, 2))
    state = slate.advance(prev.state, decay, beta, key, value)
    offset = slate.advance(offset, decay, beta, key, value)
    direct = linear(direct, decay, beta, key)
    return slate.cache.Cache(window[:, 1:].clone(), state), offset, direct


def stream(stack, prefixes, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    n = len(prefixes) * REPEATS
    suffix = torch.randint(1, 13, (n, max(LAGS)), generator=rng)
    words = torch.tensor(prefixes).repeat_interleave(2 * REPEATS)
    signs = torch.tensor([13, 14]).repeat(n)
    net = stack.nets[0]
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    cache = g.k.t.expand(stack.prev[0], 2 * n)
    calls = Counter()
    for ids in (words, signs):
        cache, _, _ = g.k.g.project(net, cache, embed[ids], calls)
    for lag, token in enumerate(suffix.unbind(1), 1):
        x = embed[token.repeat_interleave(2)]
        if lag <= 3:
            cache, _, _ = g.k.g.project(net, cache, x, calls)
            if lag == 3:
                if cache.tail.shape[1] != 3 or cache.state.shape[1:] != (4, 3, 2):
                    raise ValueError("unexpected layer-zero cache geometry")
                offset = torch.zeros_like(cache.state)
                direct = cache.state.clone()
        else:
            cache, offset, direct = advance(net, cache, x, offset, direct)
        if lag in LAGS:
            removed = cache.state - offset
            vectors = {
                "raw": cache.state,
                "offset": offset,
                "removed": removed,
                "unit": normalize(removed),
                "direct": direct,
                "direct_unit": normalize(direct),
            }
            yield lag, {k: z.reshape(n, 2, -1) for k, z in vectors.items()}, cache.tail


def scores(x, head):
    return x @ head[0] + head[1]


def measure(x, head):
    result = g.measure(x, head)
    s = scores(x, head)
    length = x.norm(dim=-1)
    result.update(
        positive_direction=int((s[:, 1] > s[:, 0]).sum()),
        mean_norm=float(length.mean()),
        min_norm=float(length.min()),
        max_norm=float(length.max()),
        zero_heads=int((x.unflatten(-1, (4, 6)) == 0).all(-1).sum()),
    )
    return result


def differences(x, y, head, direct_head):
    # Distinguish the numerical error under one frozen decoder from that
    # after fitting the same ridge independently to the direct representation.
    a, b, c = scores(x, head), scores(y, head), scores(y, direct_head)
    return {
        "max_abs": float((x - y).abs().max()),
        "max_score_error": float((a - b).abs().max()),
        "sign_errors": int(((a < 0) != (b < 0)).sum()),
        "refit_max_score_error": float((a - c).abs().max()),
        "refit_sign_errors": int(((a < 0) != (c < 0)).sum()),
    }


def audit_split(vectors, tail, heads):
    # Compare paired rows only for diagnostics after individual scoring.
    metrics = {k: measure(x, heads[k]) for k, x in vectors.items()}
    if not torch.equal(tail[::2], tail[1::2]) or metrics["offset"]["identical"] != len(
        vectors["offset"]
    ):
        raise ArithmeticError("offset path leaks the earlier signal")
    checks = {
        k: differences(vectors[k], vectors[d], heads[k], heads[d]) for k, d in CHECKS
    }
    return {"metrics": metrics, "checks": checks}


@torch.no_grad()
def audit(seed):
    stack = g.k.t.make(seed)
    heads, rows = {}, {}
    for lag, vectors, tail in stream(stack, g.TRAIN, seed + 300):
        heads[lag] = {k: g.fit(x) for k, x in vectors.items()}
        rows[lag] = {"train": audit_split(vectors, tail, heads[lag])}
    for lag, vectors, tail in stream(stack, g.TEST, seed + 400):
        rows[lag]["test"] = audit_split(vectors, tail, heads[lag])
    return {"seed": seed, "lags": rows}


def combine(rows):
    stats, checks = {}, {}
    for method in METHODS:
        items = [r["metrics"][method] for r in rows]
        total = g.combine(items)
        for key in ("positive_direction", "zero_heads"):
            total[key] = sum(x[key] for x in items)
        total["min_norm"] = min(x["min_norm"] for x in items)
        total["max_norm"] = max(x["max_norm"] for x in items)
        total["mean_norm"] = (
            sum(x["mean_norm"] * x["rows"] for x in items) / total["rows"]
        )
        stats[method] = total
    for k, _ in CHECKS:
        errors = [r["checks"][k] for r in rows]
        checks[k] = {
            name: (sum if name.endswith("sign_errors") else max)(
                v[name] for v in errors
            )
            for name in errors[0]
        }
    return {"metrics": stats, "checks": checks}


def work(lag):
    # One additional running state per path. Decay then three innovations,
    # four heads of shape 3x2. Count scalar operations, not elapsed time.
    if lag < 3:
        raise ValueError("transport starts at lag three")
    steps = lag - 3
    return {
        "steps_per_path": steps,
        "extra_bytes_per_path": 24 * 8,
        "extra_bytes_both_paths": 48 * 8,
        "exp_per_path": steps * 4,
        "mul_per_path": steps * (24 + 3 * (24 + 8 + 24)),
        "offset_add_sub": steps * 3 * (16 + 8 + 24),
        "linear_add_sub": steps * 3 * (16 + 24),
        "offset_sub_at_read": 24,
    }


def evaluate():
    cases = [audit(seed) for seed in SEEDS]
    return {
        "cases": cases,
        "penalty": g.PENALTY,
        "summary": {
            lag: {
                split: combine([c["lags"][lag][split] for c in cases])
                for split in ("train", "test")
            }
            for lag in LAGS
        },
        "work_per_row": {lag: work(lag) for lag in LAGS},
        "scope": "Incremental recurrent operations with shared projections and tail. Excludes scratch, optional per-head normalization, fitting and readout. No time or RSS estimate.",
    }


if __name__ == "__main__":
    g.k.t.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
