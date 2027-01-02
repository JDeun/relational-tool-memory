"""ONCILLA. Direct causal expansion of retention, including a nonzero prefix."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

TOL = 1e-9


def triangular(start, decay, beta, key, value, query):
    """Solve for innovations and read all tokens without a time loop.

    Key and query have already been normalized and expanded to the value heads.
    One decay applies per token. The within-token innovations remain ordered.
    """
    b, t, steps, heads, _ = value.shape
    k = key.flatten(1, 2).transpose(1, 2)
    kt = k.transpose(-1, -2)
    v = value.flatten(1, 2).transpose(1, 2)
    q = query.transpose(1, 2)
    g = beta.reshape(b, t * steps, heads, 1).transpose(1, 2)
    clock = decay.transpose(1, 2).cumsum(-1)
    elapsed = clock.repeat_interleave(steps, dim=-1)
    dist = (elapsed.unsqueeze(-1) - elapsed.unsqueeze(-2)).clamp_max(0).exp()
    # A row sees the decayed prefix plus every earlier innovation.
    lower = torch.tril((k @ kt) * dist * g, diagonal=-1)
    rhs = g * (v - (k @ start) * elapsed.exp().unsqueeze(-1))
    innovation = torch.linalg.solve_triangular(
        lower, rhs, upper=False, unitriangular=True
    )
    # The clock can pause. Causality depends on index order, never on decay.
    ends = torch.arange(steps - 1, t * steps, steps, device=k.device)
    future = torch.arange(t * steps, device=k.device) > ends[:, None]
    weights = ((q @ kt) * dist[..., steps - 1 :: steps, :]).masked_fill(future, 0)
    read = (q @ start) * clock.exp().unsqueeze(-1) + weights @ innovation
    final = start * clock[..., -1:, None].exp() + kt @ (
        dist[..., -1, :, None] * innovation
    )
    return read.transpose(1, 2) / math.sqrt(k.size(-1)), final


def direct(m, stack, ids, sites, rates):
    """Recompute projections and tails from each layer's own causal input."""
    x = stack.ctx.net.w["model.embed_tokens.weight"][ids]
    b, t = ids.shape
    saved = []
    for h, net, prev in zip(m.SITES, stack.nets, stack.prev, strict=True):
        u, packed, decay, beta = m.g.cache._project(net, x)
        taps = prev.tail.size(1)
        history = torch.cat((prev.tail.expand(b, -1, -1), packed), dim=1)
        value, key, q = m.g.cache._parts(net, history.unfold(1, taps + 1, 1))
        if h in sites:
            decay = decay * rates[..., None]
            beta = beta * rates[..., None]
        query = m.g.cache.unit(q).repeat_interleave(key.size(-2) // q.size(-2), dim=-2)
        raw, state = triangular(prev.state, decay, beta, key, value, query)
        saved.append(m.g.cache.Cache(history[:, -taps:].clone(), state))
        gate = F.silu(net.linear(m.g.cache._MIX + "z_proj", u))
        x = m.g.post(
            net, h, x.flatten(0, 1), gate.flatten(0, 1), raw.flatten(0, 1), Counter()
        ).reshape(b, t, -1)
    return x, tuple(saved)


def difference(x, y):
    if x.shape != y.shape:
        raise ValueError("different shapes")
    d = (x - y).abs()
    if not torch.isfinite(d).all():
        raise ArithmeticError("nonfinite comparison")
    return d


def mismatches(x, y):
    return int(((x > 0) != (y > 0)).sum())


def compare(left, right):
    x, cache, score = left
    y, other, ref = right
    result = {
        "hidden": float(difference(x, y).max()),
        "score": float(difference(score, ref).max()),
        "signs": mismatches(score, ref),
    }
    for field in ("tail", "state"):
        result[field] = max(
            float(difference(getattr(a, field), getattr(b, field)).max())
            for a, b in zip(cache, other, strict=True)
        )
    return result


def changed(left, right):
    x, cache, score = left
    y, other, ref = right
    out = {
        "hidden_per_token": (difference(x, y).amax(-1) > TOL).sum(0).tolist(),
        "score": int((difference(score, ref) > TOL).sum()),
        "signs": mismatches(score, ref),
    }
    for field in ("tail", "state"):
        out[field] = [
            int(
                (
                    difference(getattr(a, field), getattr(b, field)).flatten(1).amax(1)
                    > TOL
                ).sum()
            )
            for a, b in zip(cache, other, strict=True)
        ]
    return out


def audit(m, stack, ids, p, edited, sites, mode, row, data):
    n = len(ids)
    rates = torch.cat([m.controls(prob, mode) for prob in (p, edited)])
    if not torch.equal(rates[:n, 4:], rates[n:, 4:]):
        raise ValueError("edit changed suffix controls")
    coef = row["coef"]

    def score(pair):
        hidden, cache = pair
        return hidden, cache, m.predict(hidden[:, -1], coef)

    def split(triple, sl):
        hidden, cache, scores = triple
        return (
            hidden[sl],
            tuple(m.g.cache.Cache(c.tail[sl], c.state[sl]) for c in cache),
            scores[sl],
        )

    repeated = ids.repeat(2, 1)
    actual = score(m.run(stack, repeated, sites, rates))
    before = split(actual, slice(0, n))
    after = split(actual, slice(n, None))
    # Keep the quadratic triangular workspace bounded by one test batch.
    test = score(direct(m, stack, ids, sites, rates[:n]))
    edit = score(direct(m, stack, ids, sites, rates[n:]))
    fixed = torch.tensor([int(c) for c in row["codes"]], dtype=torch.bool)
    if fixed.shape != (n,):
        raise ValueError("wrong number of stored codes")
    out = {
        "original": compare(before, test),
        "edited": compare(after, edit),
        "stored_disagreements": int((fixed != (before[-1] > 0)).sum()),
        "direct_stored_disagreements": int((fixed != (test[-1] > 0)).sum()),
        "edit_changes": changed(before, after),
        "direct_edit_changes": changed(test, edit),
    }
    if mode == "soft":
        # Independent lookups, followed by a fresh run from the same prefix.
        old = [m.batch(data, edit=flag)[1] for flag in (False, True)]
        restored = torch.cat([m.controls(prob, mode) for prob in old])
        replay = score(m.run(stack, repeated, sites, restored))
        out["revoked"] = compare(before, split(replay, slice(0, n)))
        out["reapplied"] = compare(after, split(replay, slice(n, None)))
        if sites:
            # Try applying the correction only after the four event tokens.
            # All late controls coincide. This preserves the old event cache.
            _, prefix = m.run(stack, ids[:, :4], sites, rates[:n, :4])
            stale = score(
                m.run(stack._replace(prev=prefix), ids[:, 4:], sites, rates[n:, 4:])
            )
            out["stale_vs_original"] = compare(stale, (before[0][:, 4:], *before[1:]))
            out["stale_vs_edited"] = changed(stale, (after[0][:, 4:], *after[1:]))
    return out


@torch.no_grad()
def evaluate(data, fitted):
    import rtm_repair_memodaydory_margay as m

    m.t.setup()
    ids, p, signs = m.batch(data)
    new_ids, edited, new_signs = m.batch(data, edit=True)
    if not torch.equal(ids, new_ids) or not torch.equal(signs, new_signs):
        raise ValueError("edit changed input tokens")
    networks = {}
    peak = Counter()
    errors = Counter()
    preserved = {}
    for seed in m.SEEDS:
        stack = m.t.make(seed)
        untouched = tuple((c.tail.clone(), c.state.clone()) for c in stack.prev)
        ordinary = m.run(stack, ids, (), torch.ones_like(ids, dtype=p.dtype))
        rows = fitted["nets"][str(seed)]
        nets = {}
        for sites in ((), *m.CONFIGS):
            for mode in m.MODES if sites else ("soft",):
                key = m.key(sites, mode) if sites else "base"
                row = audit(m, stack, ids, p, edited, sites, mode, rows[key], data)
                nets[key] = row
                errors["stored"] += row["stored_disagreements"]
                errors["direct_stored"] += row["direct_stored_disagreements"]
                for phase in (
                    "original",
                    "edited",
                    "revoked",
                    "reapplied",
                    "stale_vs_original",
                ):
                    if phase not in row:
                        continue
                    errors[phase] += row[phase]["signs"]
                    for field in ("hidden", "state", "tail", "score"):
                        peak[field] = max(peak[field], row[phase][field])
        fresh = m.run(stack, ids, (), torch.ones_like(ids, dtype=p.dtype))
        base = rows["base"]["coef"]
        check = compare(
            (*ordinary, m.predict(ordinary[0][:, -1], base)),
            (*fresh, m.predict(fresh[0][:, -1], base)),
        )
        check["prefix"] = max(
            float(difference(a, b).max())
            for saved, prior in zip(untouched, stack.prev, strict=True)
            for a, b in zip(saved, prior, strict=True)
        )
        errors["ordinary"] += check["signs"]
        for field in ("hidden", "state", "tail", "score", "prefix"):
            peak[field] = max(peak[field], check[field])
        preserved[str(seed)] = check
        networks[str(seed)] = nets
    return {
        "tol": TOL,
        "batch": len(ids),
        "sites": m.SITES,
        "restoration": "ordinary and soft",
        "max_abs": peak,
        "within_tolerance": max(peak.values()) <= TOL,
        "sign_disagreements": errors,
        "ordinary_after_interventions": preserved,
        "nets": networks,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    )
