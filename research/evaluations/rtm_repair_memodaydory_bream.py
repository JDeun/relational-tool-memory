"""BREAM. Hide a paid write from current native reads until a later question.

Only layer 2 head 0 column 0 is edited. Its recurrence has the form
s' = A s + b for a fixed layer-1 input. Thus A d transports the difference
between written and clean paths independently of all the other columns.
"""

import json
import math
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_titanium as t
import torch
from torch.nn import functional as F

g, DT = t.g, t.DT
SEEDS = range(1908101, 1908105)
CHECKPOINTS = (32, 64, 96)
ASK = 3
TOL = 1e-8
PHASES = {"protected": slice(0, 3), "question": slice(3, 4), "suffix": slice(4, 7)}


class Reports(NamedTuple):
    prefix: torch.Tensor
    tokens: torch.Tensor
    paid: torch.Tensor


def examples(seed, n, lo):
    rng = torch.Generator().manual_seed(seed)

    def draw(k, *shape):
        return torch.randint(k, (n, *shape), generator=rng)

    prefix = lo + draw(4)
    tokens = 4 + draw(8, 7)
    tokens[:, ASK] = 12 + draw(2)
    latent = 2 * draw(2).to(DT) - 1
    paid = latent * torch.where(draw(8) == 0, -1, 1)
    data = Reports(prefix, tokens, paid)
    return data, latent * question(data)


def question(data):
    return (2 * data.tokens[:, ASK] - 25).to(DT)


def augmented(x):
    return torch.cat((x, torch.ones_like(x[:, :1])), 1)


def ridge(x, y):
    return torch.linalg.solve(x.T @ x + 1e-3 * torch.eye(x.size(1), dtype=DT), x.T @ y)


def classify(x):
    return torch.where(x >= 0, 1, -1)


def orthogonal(d, q):
    """Keep the whole difference if the read direction vanishes."""
    norm = q.square().sum(1, keepdim=True)
    return d - q * ((d * q).sum(1, keepdim=True) / torch.where(norm == 0, 1, norm))


class Stage(NamedTuple):
    cache: object
    q: torch.Tensor
    gate: torch.Tensor
    decay: torch.Tensor
    beta: torch.Tensor
    key: torch.Tensor


def advance(net, prev, x):
    u, p, d, b = g.cache._project(net, x)
    window = torch.cat((prev.tail, p[:, None]), 1)
    v, k, r = g.cache._parts(net, window.transpose(1, 2))
    state = g.s.advance(prev.state, d, b, k, v)
    q = g.s.unit(r).repeat_interleave(state.size(1) // r.size(1), 1)
    gate = F.silu(net.linear(g.cache._MIX + "z_proj", u))
    return Stage(
        g.cache.Cache(window[:, 1:].clone(), state),
        q,
        gate,
        d[:, 0],
        b.reshape(k.shape[:-1])[:, :, 0],
        k[:, :, 0],
    )


def transport(stage, delta):
    out = stage.decay.exp()[:, None] * delta
    for key, beta in zip(stage.key.unbind(1), stage.beta.unbind(1), strict=True):
        out = out - key * (beta * (out * key).sum(1))[:, None]
    return out


def add_column(cache, difference):
    state = cache.state.clone()
    state[:, 0, :, 0] += difference
    return cache._replace(state=state)


def raw(stage, cache):
    return (stage.q[..., None] * cache.state).sum(-2) / math.sqrt(stage.q.size(-1))


def native(net, h, prev, x):
    count = Counter()
    state, u, r = g.project(net, prev, x, count)
    return state, g.emit(net, h, x, u, r, state.state, count)


def prefix(stack, data):
    x = stack.ctx.net.w["model.embed_tokens.weight"][data.prefix]
    saved = []
    for h, net, c in zip(t.SITES, stack.nets, stack.prev, strict=True):
        new, x = native(net, h, t.expand(c, len(x)), x)
        saved.append(new)
    return tuple(saved)


class Fit(NamedTuple):
    write: torch.Tensor
    head: torch.Tensor


class Training(NamedTuple):
    emb: torch.Tensor
    stages: list
    h1: torch.Tensor


def prepare(stack, data):
    """Training only. The paid update never changes the layer-2 inputs."""
    lo, mid, _ = prefix(stack, data)
    embeddings = stack.ctx.net.w["model.embed_tokens.weight"]
    steps = []
    for token in data.tokens[:, : ASK + 1].T:
        lo, h1 = native(stack.nets[0], 0, lo, embeddings[token])
        stage = advance(stack.nets[1], mid, h1)
        steps.append(stage)
        mid = stage.cache
    return Training(embeddings[data.tokens[:, 0]], steps, h1)


def logit(fit, h3, data):
    head = fit.head[data.tokens[:, ASK] - 12]
    return (head * augmented(h3)).sum(1)


def training_logit(net, data, prepared, fit, mode):
    delta = (augmented(prepared.emb) @ fit.write) * data.paid[:, None]
    for i, stage in enumerate(prepared.stages):
        if i:
            delta = transport(stage, delta)
        if i < ASK and mode == "protected":
            delta = orthogonal(delta, stage.q[:, 0])
    if mode == "base":
        delta = torch.zeros_like(delta)
    y = raw(stage, add_column(stage.cache, delta))
    h3 = g.post(net, 2, prepared.h1, stage.gate, y, Counter())
    return logit(fit, h3, data)


def learn(net, train, valid, seed, mode):
    """All three objectives use identical initial parameters and update counts."""
    data, target, prepared = train
    check, labels, held = valid
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return (0.05 * torch.randn(*shape, dtype=DT, generator=rng)).requires_grad_()

    fit = Fit(draw(9, 3), draw(2, 9))
    opt = torch.optim.Adam(fit, lr=0.035)
    selection = []
    best = -1
    for i in range(1, max(CHECKPOINTS) + 1):
        opt.zero_grad(set_to_none=True)
        out = training_logit(net, data, prepared, fit, mode)
        loss = F.softplus(-target * out).mean()
        loss.backward()
        opt.step()
        if i in CHECKPOINTS:
            with torch.no_grad():
                hits = int(
                    (
                        classify(training_logit(net, check, held, fit, mode)) == labels
                    ).sum()
                )
                selection.append(
                    {
                        "step": i,
                        "hits": hits,
                        "train_loss_before_step": float(loss.detach()),
                    }
                )
                if hits > best:
                    best = hits
                    chosen = i
                    result = Fit(*(a.detach().clone() for a in fit))
    return result, {"chosen": chosen, "selection": selection}


class Trace(NamedTuple):
    h3: torch.Tensor
    h4: torch.Tensor
    state2: torch.Tensor
    tail2: torch.Tensor
    state4: torch.Tensor
    tail4: torch.Tensor


@torch.no_grad()
def replay(stack, data, fit, mode):
    """Stream native reads. Saved traces are for scoring, never future inputs."""
    if mode not in ("protected", "free", "reverse", "base", "direct"):
        raise ValueError("unknown write")
    lo, mid, hi = prefix(stack, data)
    embeddings = stack.ctx.net.w["model.embed_tokens.weight"]
    net = stack.nets[1]
    rows = []
    delta = None
    for i, token in enumerate(data.tokens.T):
        x = embeddings[token]
        lo, h1 = native(stack.nets[0], 0, lo, x)
        step = advance(net, mid, h1)
        mid = step.cache
        if i == 0 and mode != "base":
            delta = (augmented(x) @ fit.write) * data.paid[:, None]
            if mode == "reverse":
                delta = -delta
            if mode == "free":
                mid = add_column(mid, delta)
                delta = None
            else:
                delta = orthogonal(delta, step.q[:, 0])
                if mode != "direct":
                    mid = add_column(mid, delta)
        elif 0 < i < ASK and delta is not None:
            moved = transport(step, delta)
            delta = orthogonal(moved, step.q[:, 0])
            if mode != "direct":
                mid = add_column(mid, delta - moved)
        if i == ASK:
            # The literal route already contains the full paid write. Only
            # the folded route merges its three numbers at this point.
            if mode == "direct":
                mid = add_column(mid, transport(step, delta))
            delta = None
        h3 = g.post(net, 2, h1, step.gate, raw(step, mid), Counter())
        hi, h4 = native(stack.nets[2], 4, hi, h3)
        # Reconstruct the logical middle matrix for diagnostics only.
        audit = add_column(mid, delta) if mode == "direct" and i < ASK else mid
        rows.append(Trace(h3, h4, audit.state, audit.tail, hi.state, hi.tail))
    return Trace(*(torch.stack(xs, 1) for xs in zip(*rows, strict=True)))


def compare(trace, reference):
    out = {}
    for name, section in PHASES.items():
        fields = {}
        for key, x, y in zip(Trace._fields, trace, reference, strict=True):
            error = (x[:, section] - y[:, section]).abs().flatten(2).amax(2)
            if not torch.isfinite(error).all():
                raise ArithmeticError("nonfinite trace")
            fields[key] = {
                "max": float(error.max()),
                "changed": int((error > TOL).sum()),
            }
        out[name] = fields
    return out


def parity(data):
    return 2 * data.tokens.remainder(2).to(DT) - 1


def output_features(data, trace):
    return augmented(
        torch.cat(
            (
                trace.h3[:, ASK],
                data.paid[:, None],
                question(data)[:, None],
                (data.paid * question(data))[:, None],
            ),
            1,
        )
    )


def score(scores, target):
    good = classify(scores["protected"]) == target
    out = {}
    for name, s in scores.items():
        if not torch.isfinite(s).all():
            raise ArithmeticError("nonfinite logit")
        hit = classify(s) == target
        out[name] = {
            "hits": int(hit.sum()),
            "fixed": int((good & ~hit).sum()),
            "lost": int((hit & ~good).sum()),
        }
    return out


def ordinary(pred, data):
    target = parity(data)
    base = pred["base"] == target
    out = {}
    for key in ("protected", "suffix"):
        section = PHASES[key]
        out[key] = {}
        for name, p in pred.items():
            h = p[:, section] == target[:, section]
            b = base[:, section]
            out[key][name] = {
                "hits": int(h.sum()),
                "fixed": int((h & ~b).sum()),
                "lost": int((b & ~h).sum()),
            }
    return out


def run(seed):
    stack = t.make(seed)
    train, y = examples(seed + 10, 384, 16)
    valid, labels = examples(seed + 20, 128, 20)
    inputs = train, y, prepare(stack, train)
    select = valid, labels, prepare(stack, valid)
    params = {}
    history = {}
    for mode in ("protected", "free", "base"):
        params[mode], history[mode] = learn(
            stack.nets[1], inputs, select, seed + 30, mode
        )
    chosen = params["protected"]
    ordinary_train = replay(stack, train, None, "base")
    include = torch.arange(7) != ASK
    probe = ridge(
        augmented(ordinary_train.h4[:, include].reshape(-1, 8)),
        parity(train)[:, include].reshape(-1),
    )
    late = ridge(output_features(train, ordinary_train), y)
    data, target = examples(seed + 40, 256, 24)
    traces = {
        m: replay(stack, data, params.get(m, chosen), m)
        for m in ("base", "protected", "direct", "free", "reverse")
    }
    traces["free_shared"] = replay(stack, data, chosen, "free")
    scores = {
        name: logit(params.get(name, chosen), z.h3[:, ASK], data)
        for name, z in traces.items()
    }
    scores.update(
        removed=logit(chosen, traces["base"].h3[:, ASK], data),
        output=output_features(data, traces["base"]) @ late,
        sensor=data.paid * question(data),
    )
    predict = {
        name: classify(augmented(z.h4.reshape(-1, 8)) @ probe).reshape_as(data.tokens)
        for name, z in traces.items()
    }
    changes = {
        name: compare(traces[name], traces["base"])
        for name in ("protected", "free", "free_shared")
    }
    changes["exact"] = compare(traces["direct"], traces["protected"])
    return {
        "seed": seed,
        "selection": history,
        "changes": changes,
        "logit_error": float((scores["protected"] - scores["direct"]).abs().max()),
        "target": score(scores, target),
        "ordinary": ordinary(predict, data),
    }


def summarize(rows):
    def combine(parts, key):
        if isinstance(parts[0], dict):
            return {k: combine([v[k] for v in parts], k) for k in parts[0]}
        return max(parts) if key in ("max", "logit_error") else sum(parts)

    result = {
        k: combine([row[k] for row in rows], k)
        for k in ("changes", "logit_error", "target", "ordinary")
    }
    for k, metrics in result["target"].items():
        margins = [r["target"][k]["fixed"] - r["target"][k]["lost"] for r in rows]
        metrics["leave_network"] = sum(margins) - max(margins)
    return result


if __name__ == "__main__":
    t.setup()
    rows = [run(s) for s in SEEDS]
    print(
        json.dumps(
            {
                "rows": rows,
                "summary": summarize(rows),
                "tolerance": TOL,
                "accounting": {
                    "paid_per_test_history": 1,
                    "common_cache_scalars": 504,
                    "protected_extra_peak_live_scalars": 3,
                    "direct_extra_peak_live_scalars": 3,
                    "free_extra_live_scalars": 0,
                    "scalar_bytes": 8,
                    "excludes": [
                        "audit traces",
                        "current-step temporaries",
                        "training",
                        "shared weights",
                        "allocator",
                    ],
                },
            },
            sort_keys=True,
            allow_nan=False,
        )
    )
