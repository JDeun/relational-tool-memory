"""PIKE. Renew a signed observation inside layer 2 during ordinary reads.

The physical routes carry the actual modified Dory cache and an unmodified
three-cell reference column. No sign or amplitude from the previous tick is
passed to the next. The direct route carries a scalar alongside a clean cache.
"""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_bream as b
import torch
from torch.nn import functional as F

t, g, DT = b.t, b.g, b.DT
SEEDS = range(1918101, 1918105)
RATES = (15, 11, 5, 1)
TRAINED = ("aligned", "norm", "ungated", "base")
ASK = b.ASK


def context(data):
    return data.tokens[:, 0] - 4


def sample(seed, n, lo, rates):
    rng = torch.Generator().manual_seed(seed)

    def draw(k, *shape):
        return torch.randint(k, (n, *shape), generator=rng)

    prefix = lo + draw(4)
    tokens = 4 + draw(8, 7)
    c = draw(4)
    tokens[:, 0] = 4 + c
    tokens[:, ASK] = 12 + draw(2)
    truth = 2 * draw(2).to(DT) - 1
    report = truth * torch.where(draw(16) < rates[c], 1, -1)
    data = b.Reports(prefix, tokens, report)
    return data, b.question(data) * truth


def unit(x):
    # An exactly vanishing transport is recorded as zero; never invent a sign.
    n = x.norm(dim=1, keepdim=True)
    return x / torch.where(n > 0, n, 1)


def tangent(q):
    """Project the least-aligned coordinate. Its own entry >= sqrt(2/3)."""
    axis = F.one_hot(q.abs().argmin(1), 3).to(q.dtype)
    return unit(b.orthogonal(axis, q))


def decode(d):
    """Only for the canonical tangent. The largest entry carries the sign."""
    pivot = d.gather(1, d.abs().argmax(1, keepdim=True)).squeeze(1)
    return pivot.sign() * d.norm(dim=1)


def release(step, aligned):
    d = unit(step.q[:, 0])
    return d * step.gate[:, :1].sign() if aligned else d


def renew(step, previous, moved, i, mode):
    if mode == "norm":
        if i == ASK:
            return moved
        return unit(b.orthogonal(moved, step.q[:, 0])) * previous.norm(
            dim=1, keepdim=True
        )
    axis = release(step, mode != "ungated") if i == ASK else tangent(step.q[:, 0])
    return axis * decode(previous)[:, None]


def code(embedding, report, weight):
    return report * torch.tanh(b.augmented(embedding) @ weight)


class Feature(NamedTuple):
    data: b.Reports
    emb: torch.Tensor
    h1: torch.Tensor
    gate: torch.Tensor
    raw: torch.Tensor
    coefficient: torch.Tensor


def features(data, prepared, mode):
    """Every renewal is homogeneous in the signed amplitude, even for z<0.
    Evaluate the response to unit amplitude once for training, then multiply.
    """
    first, *later = prepared.stages
    d = tangent(first.q[:, 0])
    for i, step in enumerate(later, 1):
        d = renew(step, d, b.transport(step, d), i, mode)
    dot = (step.q[:, 0] * d).sum(1) / math.sqrt(3)
    if mode == "base":
        dot = torch.zeros_like(dot)
    return Feature(
        data, prepared.emb, prepared.h1, step.gate, b.raw(step, step.cache), dot
    )


def training_logits(net, fit, f):
    y = f.raw.clone()
    y[:, 0, 0] += code(f.emb, f.data.paid, fit.write) * f.coefficient
    hidden = g.post(net, 2, f.h1, f.gate, y, Counter())
    return b.logit(fit, hidden, f.data)


def learn(net, train, valid, seed, mode):
    rng = torch.Generator().manual_seed(seed)

    def init(*shape):
        return (0.05 * torch.randn(*shape, dtype=DT, generator=rng)).requires_grad_()

    x, y, px = train
    v, z, pv = valid
    train_x, valid_x = features(x, px, mode), features(v, pv, mode)
    fit = b.Fit(init(9), init(2, 9))
    opt = torch.optim.Adam(fit, lr=0.035)
    best = -1
    checkpoints = []
    for i in range(1, max(b.CHECKPOINTS) + 1):
        opt.zero_grad(set_to_none=True)
        loss = F.softplus(-y * training_logits(net, fit, train_x)).mean()
        loss.backward()
        opt.step()
        if i in b.CHECKPOINTS:
            with torch.no_grad():
                hits = int((b.classify(training_logits(net, fit, valid_x)) == z).sum())
                checkpoints.append([i, hits])
                if hits > best:
                    best = hits
                    chosen = i
                    result = b.Fit(*(x.detach().clone() for x in fit))
    return result, {"chosen": chosen, "selection": checkpoints}


def replace(cache, col):
    state = cache.state.clone()
    state[:, 0, :, 0] = col
    return cache._replace(state=state)


def middle(net, prev, x, stage, cost):
    cost["read2"] += 1
    cost["mlp3"] += 1
    return g.post(net, 2, x, stage.gate, b.raw(stage, prev), Counter())


@torch.no_grad()
def replay(stack, data, fit, mode, reset=False):
    """Each tick is one batch. Trace arrays are audit outputs only.

    Reset emits the intervention's h3/h4 but commits the caches of a second
    question pass with the clean reference column restored. Prefix, h1 and
    incoming layer-4 cache are shared. All continuation tokens are fixed.
    """
    if mode not in (*TRAINED, "direct", "reverse") or (reset and mode != "aligned"):
        raise ValueError("unsupported path")
    lo, mid, hi = b.prefix(stack, data)
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    net = stack.nets[1]
    cost = Counter()
    rows = []
    reference = None
    scalar = None
    for i, token in enumerate(data.tokens.T):
        x = embed[token]
        cost["advance0"] += 1
        lo, h1 = b.native(stack.nets[0], 0, lo, x)
        if i == ASK and reset:
            original = replace(mid, reference)
            clean = b.advance(net, original, h1)
            cost["advance2"] += 1
            clean_h3 = middle(net, clean.cache, h1, clean, cost)
            clean_hi, _ = b.native(stack.nets[2], 4, hi, clean_h3)
            cost["advance4"] += 1
        step = b.advance(net, mid, h1)
        cost["advance2"] += 1
        saved = step.cache
        if mode == "direct":
            if i == 0:
                scalar = code(x, data.paid, fit.write)
            if i == ASK:
                saved = b.add_column(saved, release(step, True) * scalar[:, None])
                scalar = None
        elif mode != "base" and i <= ASK:
            if i == 0:
                reference = saved.state[:, 0, :, 0].clone()
                report = -data.paid if mode == "reverse" else data.paid
                changed = tangent(step.q[:, 0]) * code(x, report, fit.write)[:, None]
            else:
                # Recover the amplitude from the actual stored column, not
                # from a copy of the paid report, decoder or retained scalar.
                previous = mid.state[:, 0, :, 0] - reference
                moved = b.transport(step, previous)
                cost["transport3"] += 1
                reference = saved.state[:, 0, :, 0] - moved
                changed = renew(step, previous, moved, i, mode)
            saved = replace(saved, reference + changed)
            if i == ASK:
                reference = None
        h3 = middle(net, saved, h1, step, cost)
        hi, h4 = b.native(stack.nets[2], 4, hi, h3)
        cost["advance4"] += 1
        mid = saved
        if i == ASK and reset:
            mid, hi = clean.cache, clean_hi
        # Only for the logical-state comparison. The direct path keeps its
        # clean matrix between reads and merges the signal at the question.
        audit = mid
        if mode == "direct" and i < ASK:
            audit = b.add_column(mid, tangent(step.q[:, 0]) * scalar[:, None])
        rows.append(b.Trace(h3, h4, audit.state, audit.tail, hi.state, hi.tail))
    return b.Trace(*(torch.stack(col, 1) for col in zip(*rows, strict=True))), dict(
        cost
    )


def calibration(train, target):
    matched = train.paid * target * b.question(train)
    c = context(train)
    return torch.stack([matched[c == i].sum() for i in range(4)])


def predict(stack, fits, data, weights, probe):
    traces = {}
    costs = {}
    for name in (*TRAINED, "direct", "reverse", "no_align", "reset"):
        mode = {"reset": "aligned", "no_align": "ungated"}.get(name, name)
        traces[name], costs[name] = replay(
            stack, data, fits.get(name, fits["aligned"]), mode, name == "reset"
        )
    out = {
        k: b.logit(fits.get(k, fits["aligned"]), v.h3[:, ASK], data)
        for k, v in traces.items()
    }
    out["removed"] = b.logit(fits["aligned"], traces["base"].h3[:, ASK], data)
    out["raw"] = b.question(data) * data.paid
    out["sensor"] = out["raw"] * b.classify(weights[context(data)])
    ordinary = {
        k: b.classify(b.augmented(v.h4.reshape(-1, 8)) @ probe).reshape_as(data.tokens)
        for k, v in traces.items()
    }
    return traces, costs, out, ordinary


def grade(out, y):
    best = b.classify(out["aligned"]) == y
    results = {}
    for name, x in out.items():
        if not bool(torch.isfinite(x).all()):
            raise ArithmeticError("invalid output")
        right = b.classify(x) == y
        results[name] = {
            "hits": int(right.sum()),
            "fixed": int((best & ~right).sum()),
            "lost": int((~best & right).sum()),
        }
    return {"n": len(y), "metrics": results}


def run(seed):
    stack = t.make(seed)
    rng = torch.Generator().manual_seed(seed + 10)
    rates = torch.tensor(RATES)[torch.randperm(4, generator=rng)]
    train, y = sample(seed + 20, 384, 16, rates)
    valid, z = sample(seed + 30, 128, 20, rates)
    tx = train, y, b.prepare(stack, train)
    vx = valid, z, b.prepare(stack, valid)
    fits = {}
    select = {}
    for mode in TRAINED:
        fits[mode], select[mode] = learn(stack.nets[1], tx, vx, seed + 40, mode)
    weights = calibration(train, y)
    original, _ = replay(stack, train, None, "base")
    include = torch.arange(7) != ASK
    probe = b.ridge(
        b.augmented(original.h4[:, include].reshape(-1, 8)),
        b.parity(train)[:, include].reshape(-1),
    )
    data, target = sample(seed + 50, 256, 24, rates)
    traces, costs, out, ordinary = predict(stack, fits, data, weights, probe)
    changes = {
        k: b.compare(traces[k], traces["base"])
        for k in ("aligned", "norm", "no_align", "reset")
    }
    changes["exact"] = b.compare(traces["direct"], traces["aligned"])
    by_rate = {}
    for i, rate in enumerate(rates.tolist()):
        mask = context(data) == i
        by_rate[str(rate)] = grade({k: v[mask] for k, v in out.items()}, target[mask])
    embedding = stack.ctx.net.w["model.embed_tokens.weight"][4:8]
    coefficients = torch.tanh(b.augmented(embedding) @ fits["aligned"].write)
    return {
        "seed": seed,
        "rates_out_of_16": rates.tolist(),
        "training_support": weights.tolist(),
        "learned_amplitudes": coefficients.tolist(),
        "selection": select,
        "cost": costs,
        "target": grade(out, target),
        "by_rate": by_rate,
        "ordinary": b.ordinary(ordinary, data),
        "changes": changes,
        "logit_error": float((out["aligned"] - out["direct"]).abs().max()),
    }


def summarize(rows):
    def merge(parts, key):
        if isinstance(parts[0], dict):
            return {k: merge([v[k] for v in parts], k) for k in parts[0]}
        return max(parts) if key in ("max", "logit_error") else sum(parts)

    totals = {
        k: merge([r[k] for r in rows], k)
        for k in ("target", "by_rate", "ordinary", "changes", "logit_error")
    }
    for k, v in totals["target"]["metrics"].items():
        gaps = [
            z["target"]["metrics"][k]["fixed"] - z["target"]["metrics"][k]["lost"]
            for z in rows
        ]
        v["leave_network"] = sum(gaps) - max(gaps)
    n = totals["target"]["n"]
    delta = (
        totals["target"]["metrics"]["sensor"]["hits"]
        - totals["target"]["metrics"]["aligned"]["hits"]
    )
    totals["shortfall"] = delta / n
    totals["within_3pp"] = 100 * delta <= 3 * n
    return totals


if __name__ == "__main__":
    t.setup()
    rows = [run(s) for s in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize(rows),
                "tol": b.TOL,
                "accounting": {
                    "common_cache_scalars": 504,
                    "physical_reference_scalars": 3,
                    "direct_extra_scalars": 1,
                    "scalar_bytes": 8,
                    "paid_per_history": 1,
                    "cost_unit": "batch steps per seven tokens after prefix",
                    "excluded": [
                        "training",
                        "shared weights",
                        "audit arrays",
                        "allocator",
                        "within-step tensors including reset branch",
                    ],
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
