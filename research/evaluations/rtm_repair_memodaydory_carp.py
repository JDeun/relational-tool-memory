"""CARP. Pass one calibrated sign through a native cell without a shadow value.

Only the storage of the marked cell is rounded. The dense tensors and all
subsequent arithmetic are FP64. This tests numerical retention, not RSS.
A rejected row is never credited with a correct relationship prediction.
"""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_bream as b
import torch
from torch.nn import functional as F

t, g, DT, ASK = b.t, b.g, b.DT, b.ASK
SEEDS = range(1922101, 1922105)
RATES = (31, 23, 9, 1)
PRECISIONS = {"fp64": DT, "fp32": torch.float32, "bf16": torch.bfloat16}


def sample(seed, n, lo, rates):
    rng = torch.Generator().manual_seed(seed)

    def rand(k, *dims):
        return torch.randint(k, (n, *dims), generator=rng)

    prefix = lo + rand(4)
    tokens = 4 + rand(8, 7)
    ctx = rand(4)
    tokens[:, 0] = 4 + ctx
    tokens[:, ASK] = 12 + rand(2)
    latent = rand(2).to(DT) * 2 - 1
    paid = latent * torch.where(rand(32) < rates[ctx], 1, -1)
    seen = b.Reports(prefix, tokens, paid)
    return seen, latent * b.question(seen)


def design(stack, data):
    return b.augmented(stack.ctx.net.w["model.embed_tokens.weight"][data.tokens[:, 0]])


def calibrate(stack, data, y):
    return b.ridge(design(stack, data), data.paid * b.question(data) * y)


def encode(x, m, bound, dtype):
    """Return stored values and two disjoint rejection reasons."""
    if bound <= 0:
        raise ValueError("nonpositive offset")
    fail = ~(x.abs() < bound)
    rounded = (x + bound * m).to(dtype).to(DT)
    bad = (~torch.isfinite(rounded) | (rounded == 0)) & ~fail
    return torch.where(fail | bad, x, rounded), fail, bad


def decode(cell, bound):
    bit = cell.sign()
    return bit, cell - bound * bit


def replace(cache, value):
    # The clone isolates prior audit snapshots. It is not a reference column.
    state = cache.state.clone()
    state[:, 0, 0, 0] = value
    return cache._replace(state=state)


def post(net, h1, step, raw):
    return g.post(net, 2, h1, step.gate, raw, Counter())


def temporary(net, h1, step, m, w):
    """Form the actual 4x3x2 temporary write, leaving the stored state alone."""
    axis = F.normalize(step.q, dim=2)
    amplitude = (m[:, None] * step.gate.sign() * w).reshape(-1, 4, 2)
    patch = axis[:, :, :, None] * amplitude[:, :, None, :]
    changed = step.cache._replace(state=step.cache.state + patch)
    return post(net, h1, step, b.raw(step, changed))


def folded(net, h1, step, m, w):
    """Contract each unit query axis against its own native read direction."""
    length = step.q.norm(dim=2, keepdim=True)
    factor = (length.square() / length.clamp_min(1e-12)) / math.sqrt(3)
    shift = (m[:, None] * step.gate.sign() * w).reshape(-1, 4, 2) * factor
    return post(net, h1, step, b.raw(step, step.cache) + shift)


class Trial(NamedTuple):
    trace: b.Trace
    relation: torch.Tensor
    admitted: torch.Tensor
    stats: dict


def peak(a):
    return float(a.abs().max()) if a.numel() else 0.0


@torch.no_grad()
def replay(
    stack, data, reg=None, w=None, mode="clean", bound=1.0, dtype=DT, reverse=False
):
    """The only carrier in marked mode is the post-read layer-2 cache cell.

    'live' tracks which rows are still in the experiment. Neither original
    cell values nor sign labels are used as inputs to a later marked tick.
    """
    if mode not in ("clean", "marked", "direct"):
        raise ValueError("unknown route")
    lo, mid, hi = b.prefix(stack, data)
    embed = stack.ctx.net.w["model.embed_tokens.weight"]
    net = stack.nets[1]
    live = torch.ones(len(data.tokens), dtype=torch.bool)
    # One extra Bool only for the direct path.
    external = None
    rows = []
    stats = {
        "bound_reject": 0,
        "storage_reject": 0,
        "bit_errors": 0,
        "restores": 0,
        "writes": 0,
        "ordinary_steps": 0,
        "extra_post_mlp": 0,
        "peak_roundtrip": 0.0,
        "peak_abs_cell": 0.0,
        "above_tol": 0,
        "attempts": 0,
        "unmarked_casts": 0,
    }
    for i, token in enumerate(data.tokens.T):
        m = None
        if mode == "marked" and 0 < i <= ASK:
            cell = mid.state[:, 0, 0, 0]
            m, restored = decode(cell, bound)
            mid = replace(mid, torch.where(live, restored, cell))
            stats["restores"] += int(live.sum())
        x = embed[token]
        lo, h1 = b.native(stack.nets[0], 0, lo, x)
        step = b.advance(net, mid, h1)
        mid = step.cache
        h3 = post(net, h1, step, b.raw(step, mid))
        hi, h4 = b.native(stack.nets[2], 4, hi, h3)
        stats["ordinary_steps"] += len(x)
        # The ordinary trace samples the state used by each unmarked read.
        rows.append(b.Trace(h3, h4, mid.state, mid.tail, hi.state, hi.tail))
        if i == 0 and mode != "clean":
            m = b.classify((b.augmented(x) @ reg) * data.paid).to(DT)
            if reverse:
                m = -m
            if mode == "direct":
                external = m > 0
        if i < ASK and mode == "marked":
            cell = mid.state[:, 0, 0, 0]
            stored, fail, bad = encode(cell, m, bound, dtype)
            stats["attempts"] += int(live.sum())
            stats["bound_reject"] += int((live & fail).sum())
            stats["storage_reject"] += int((live & bad).sum())
            stats["peak_abs_cell"] = max(stats["peak_abs_cell"], peak(cell[live]))
            live = live & ~fail & ~bad
            stats["writes"] += int(live.sum())
            # Audit immediately; these diagnostic values never feed the model.
            recovered, back = decode(stored, bound)
            err = (back - cell)[live].abs()
            stats["bit_errors"] += int(((recovered != m) & live).sum())
            stats["peak_roundtrip"] = max(stats["peak_roundtrip"], peak(err))
            stats["above_tol"] += int((err > b.TOL).sum())
            mid = replace(mid, torch.where(live, stored, cell))
        elif i < ASK and mode == "clean" and dtype != DT:
            cell = mid.state[:, 0, 0, 0]
            mid = replace(mid, cell.to(dtype).to(DT))
            stats["unmarked_casts"] += len(cell)
        if i == ASK:
            if mode == "clean":
                relation = h3
            elif mode == "marked":
                # No temporary branch on rejected inputs. The clean output is
                # a placeholder only and cannot count as a correct answer.
                relation = h3.clone()
                if live.any():
                    active = b.Stage(
                        g.cache.Cache(mid.tail[live], mid.state[live]),
                        *(z[live] for z in step[1:]),
                    )
                    relation[live] = temporary(net, h1[live], active, m[live], w)
                stats["extra_post_mlp"] += int(live.sum())
            else:
                relation = folded(net, h1, step, external.to(DT) * 2 - 1, w)
                stats["extra_post_mlp"] += len(h1)
    if stats["writes"] != stats["restores"]:
        raise ArithmeticError("unrestored mark")
    trace = b.Trace(*(torch.stack(fields, 1) for fields in zip(*rows, strict=True)))
    return Trial(trace, relation, live, stats)


class Features(NamedTuple):
    data: b.Reports
    h1: torch.Tensor
    step: b.Stage
    m: torch.Tensor


def prepare(stack, data, reg):
    seq = b.prepare(stack, data)
    m = b.classify((b.augmented(seq.emb) @ reg) * data.paid).to(DT)
    return Features(data, seq.h1, seq.stages[-1], m)


def training_score(net, f, fit):
    return b.logit(fit, folded(net, f.h1, f.step, f.m, fit.write), f.data)


def fit_head(net, train, valid, mode, seed):
    x, y = train
    check, z = valid
    rng = torch.Generator().manual_seed(seed)

    def init(*shape):
        return (0.05 * torch.randn(*shape, dtype=DT, generator=rng)).requires_grad_()

    w, head = init(8), init(2, 9)
    mask = torch.ones(8, dtype=DT)
    if mode == "single":
        mask[1:] = 0
    if mode == "base":
        mask.zero_()
    opt = torch.optim.Adam([w, head], lr=0.035)

    def current():
        return b.Fit(2 * F.normalize(w * mask, dim=0), head)

    best = -1
    checkpoints = []
    for i in range(1, max(b.CHECKPOINTS) + 1):
        opt.zero_grad(set_to_none=True)
        loss = F.softplus(-y * training_score(net, x, current())).mean()
        loss.backward()
        opt.step()
        if i in b.CHECKPOINTS:
            with torch.no_grad():
                fit = current()
                count = int((b.classify(training_score(net, check, fit)) == z).sum())
                checkpoints.append([i, count])
                if count > best:
                    chosen = i
                    best = count
                    result = b.Fit(*(v.detach().clone() for v in fit))
    return result, {
        "chosen": chosen,
        "checkpoints": checkpoints,
        "direction": result.write.tolist(),
    }


def comparison(trial, ref):
    """Only admitted rows enter fidelity checks; all rejections count as misses."""
    keep = trial.admitted
    out = {"rows": int(keep.sum())}
    for label, section in b.PHASES.items():
        metrics = {}
        for key, x, y in zip(b.Trace._fields, trial.trace, ref.trace, strict=True):
            dif = (x[keep, section] - y[keep, section]).abs().flatten(2).amax(2)
            if not bool(torch.isfinite(dif).all()):
                raise ArithmeticError("bad trace")
            metrics[key] = {"peak": peak(dif), "changed": int((dif > b.TOL).sum())}
        out[label] = metrics
    return out


def grade(scores, masks, target):
    hits = {k: (b.classify(x) == target) & masks[k] for k, x in scores.items()}
    ref = hits["multi"]
    return {
        k: {
            "hits": int(v.sum()),
            "fixed": int((ref & ~v).sum()),
            "lost": int((~ref & v).sum()),
            "rejected": int((~masks[k]).sum()),
        }
        for k, v in hits.items()
    }


@torch.no_grad()
def assess(stack, fits, reg, probe, data, target):
    fit = fits["multi"]
    clean = {k: replay(stack, data, dtype=p) for k, p in PRECISIONS.items()}
    base = clean["fp64"]
    route = {
        "direct": replay(stack, data, reg, fit.write, "direct"),
        "reverse": replay(stack, data, reg, fit.write, "marked", reverse=True),
        "single": replay(stack, data, reg, fits["single"].write, "marked"),
    }
    match = {}
    for size, bound in (("wide", 1.0), ("small", 1 / 64)):
        for label, dtype in PRECISIONS.items():
            key = "multi" if size == "wide" and label == "fp64" else size + "_" + label
            route[key] = replay(stack, data, reg, fit.write, "marked", bound, dtype)
            match[key] = label
    trials = {"base": base, **route}
    score = {k: b.logit(fits.get(k, fit), r.relation, data) for k, r in trials.items()}
    score["removed"] = b.logit(fit, base.relation, data)
    score["raw"] = data.paid * b.question(data)
    score["sensor"] = b.classify(design(stack, data) @ reg) * score["raw"]
    if not all(bool(torch.isfinite(v).all()) for v in score.values()):
        raise ArithmeticError("nonfinite score")
    masks = {k: trials.get(k, base).admitted for k in score}
    predict = {
        k: b.classify(b.augmented(z.trace.h4.reshape(-1, 8)) @ probe).reshape_as(
            data.tokens
        )
        for k, z in trials.items()
    }
    sensitivity = {}
    for name, precision in match.items():
        path = route[name]
        keep = path.admitted
        ref = route["direct"]
        diff = path.relation[keep] - ref.relation[keep]
        sensitivity[name] = {
            "peak_special_h3": peak(diff),
            "peak_logit": peak((score[name] - score["direct"])[keep]),
            "decision_changes": int(
                ((b.classify(score[name]) != b.classify(score["direct"])) & keep).sum()
            ),
            "clean": comparison(path, base),
            "matched": comparison(path, clean[precision]),
        }
    return {
        "target": grade(score, masks, target),
        "stats": {k: r.stats for k, r in trials.items()},
        "sensitivity": sensitivity,
        "ordinary": b.ordinary(predict, data),
        "unmarked": {k: comparison(r, base) for k, r in clean.items() if k != "fp64"},
    }


def run(seed):
    stack = t.make(seed)
    rates = torch.tensor(RATES)[
        torch.randperm(4, generator=torch.Generator().manual_seed(seed + 10))
    ]
    train, y = sample(seed + 20, 384, 16, rates)
    valid, z = sample(seed + 30, 128, 20, rates)
    reg = calibrate(stack, train, y)
    tx = (prepare(stack, train, reg), y)
    vx = (prepare(stack, valid, reg), z)
    fits = {}
    selection = {}
    for mode in ("multi", "single", "base"):
        fits[mode], selection[mode] = fit_head(stack.nets[1], tx, vx, mode, seed + 40)
    clean = replay(stack, train).trace
    keep = torch.arange(7) != ASK
    probe = b.ridge(
        b.augmented(clean.h4[:, keep].reshape(-1, 8)),
        b.parity(train)[:, keep].reshape(-1),
    )
    data, target = sample(seed + 50, 256, 24, rates)
    contexts = stack.ctx.net.w["model.embed_tokens.weight"][4:8]
    return {
        "seed": seed,
        "rates_out_of_32": rates.tolist(),
        "context_scores": (b.augmented(contexts) @ reg).tolist(),
        "selection": selection,
        **assess(stack, fits, reg, probe, data, target),
    }


def summarize(rows):
    def merge(sequence, key):
        if isinstance(sequence[0], dict):
            return {k: merge([s[k] for s in sequence], k) for k in sequence[0]}
        return max(sequence) if key.startswith("peak") else sum(sequence)

    result = {
        k: merge([r[k] for r in rows], k)
        for k in ("target", "stats", "sensitivity", "ordinary", "unmarked")
    }
    for key, record in result["target"].items():
        gap = [r["target"][key]["fixed"] - r["target"][key]["lost"] for r in rows]
        record["leave_network"] = sum(gap) - max(gap)
    info = result["sensitivity"]["multi"]
    best = result["target"]["multi"]
    physical = result["stats"]["multi"]
    n = info["clean"]["rows"] + best["rejected"]
    worst = max(
        info["clean"][part][field]["peak"]
        for part in b.PHASES
        for field in b.Trace._fields
    )
    result["criteria"] = {
        "no_rejections": best["rejected"] == 0,
        "no_bit_errors": physical["bit_errors"] == 0,
        "preserved": worst <= b.TOL,
        "direct_equal": info["decision_changes"] == 0
        and max(info["peak_logit"], info["peak_special_h3"]) <= b.TOL,
        "beats_single": best["hits"] > result["target"]["single"]["hits"],
        "within_1pp": 100 * (result["target"]["sensor"]["hits"] - best["hits"]) <= n,
    }
    return result


if __name__ == "__main__":
    t.setup()
    rows = [run(seed) for seed in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize(rows),
                "tolerance": b.TOL,
                "accounting": {
                    "paid_per_history": 1,
                    "cache_scalars": 504,
                    "reference_cells": 0,
                    "direct_bool": 1,
                    "marked_live_mask_bool": 1,
                    "temporary_question_matrix_elements": 24,
                    "direct_temporary_question_matrix_elements": 0,
                    "note": "Mask records rejection, not sign. Ordinary parity scored on all rows. FP32/BF16 storage emulated by round trip in FP64 cache. Counts exclude prefix, training, diagnostics and allocation.",
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
