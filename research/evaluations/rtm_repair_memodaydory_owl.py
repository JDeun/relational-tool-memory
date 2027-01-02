"""OWL. A conditional layer-0/2 write changes which sensor drives the next decision."""

import json
from collections import Counter
from typing import NamedTuple

import rtm_repair_memodaydory_grebe as a
import torch
from torch.nn import functional as F

t, g, DT = a.t, a.g, a.DT
SEEDS = range(1873101, 1873105)
T = 12
OPTIONS = ((0, False), (0, True), (2, False), (2, True))
TOL = 1e-8


class History(NamedTuple):
    words: torch.Tensor
    truth: torch.Tensor


def draw(seed, theta, n, base, length=T):
    rng = torch.Generator().manual_seed(seed)

    def r(m, *dims):
        return torch.randint(m, (n, *dims), generator=rng)

    y = r(2, length + 1)
    use_a = (2 * y[:, :-1] - 1) * theta > 0
    reliable = y[:, 1:] ^ (r(16, length) >= 13).long()
    fair = r(2, length)
    code = 2 * torch.where(use_a, reliable, fair) + torch.where(use_a, fair, reliable)
    return History(
        torch.cat((base + r(4, 1), 4 + y[:, 0:1], 12 + code), 1),
        2 * y[:, 1:].to(DT) - 1,
    )


def start(words):
    return (2 * words[:, 1] - 9).to(DT)


def prior_labels(train):
    return torch.cat([start(train.words)[:, None], train.truth[:, :-1]], 1)


def reports(words):
    c = words[:, 2:] - 12
    return 2 * torch.stack([c // 2, c % 2], 2).to(DT) - 1


def learn_theta(train):
    # On a disagreement the signed product says which wiring was correct.
    p = reports(train.words)
    support = (p[:, :, 0] - p[:, :, 1]) * prior_labels(train) * train.truth / 2
    return 1 if support.sum() >= 0 else -1


class Batch(NamedTuple):
    frames: list
    saved: tuple


def build(stack, words):
    prev = a.roll(stack, a.initial(stack, len(words)), words[:, :2])
    allpairs = reports(words)
    frames = []
    for j, token in enumerate(words[:, 2:].T):
        x = stack.ctx.net.w["model.embed_tokens.weight"][token]
        frames.append(a.Frame(prev, x, torch.zeros(len(x), dtype=DT), allpairs[:, j]))
        prev = a.roll(stack, prev, token[:, None])
    return Batch(frames, prev)


def join(frames, signs):
    states = tuple(
        g.cache.Cache(*(torch.cat([f.prev[i][j] for f in frames]) for j in range(2)))
        for i in range(3)
    )
    return a.Frame(
        states,
        torch.cat([f.x for f in frames]),
        signs.T.reshape(-1),
        torch.cat([f.reports for f in frames]),
    )


def conflict(f):
    return f.reports[:, 0] != f.reports[:, 1]


def hidden(stack, f, site, w, direct=False):
    x = f.x
    for net, h, p in zip(stack.nets[:2], (0, 2), f.prev[:2], strict=True):
        if direct:
            mem = g.q.resolve(stack.ctx._replace(second=net, previous=p), x)
            raw = mem.offset + (mem.direction[..., None] * p.state).sum(-2)
            if h == site:
                raw = raw + (mem.direction[..., None] * a.delta(f.sign, w)).sum(-2)
            x = g.post(net, h, x, mem.gate, raw, Counter())
        else:
            if h == site:
                p = p._replace(state=p.state + a.delta(f.sign, w))
            _, x = a.step(net, h, p, x)
    return x


def read(x, reports, head):
    if head.size(0) == 1:
        return x @ head[0, :8] + head[0, 8]
    w = head[(reports[:, 0] > 0).long()]
    return (w[:, :8] * x).sum(1) + w[:, 8]


def fit_gate(stack, flat, y, site, separate, seed):
    rng = torch.Generator().manual_seed(seed)
    w = torch.zeros(4, 3, 2, dtype=DT, requires_grad=True)
    head = torch.zeros(2 if separate else 1, 9, dtype=DT, requires_grad=True)
    opt = torch.optim.Adam([w, head], lr=0.04)
    ids = conflict(flat).nonzero().flatten()
    for _ in range(128):
        i = ids[torch.randint(len(ids), (96,), generator=rng)]
        f = a.pick(flat, i)
        x = hidden(stack, f, site, w)
        loss = F.softplus(-y[i] * read(x, f.reports, head)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return w.detach(), head.detach()


def choose(score):
    return torch.where(score > 0, 1.0, -1.0).to(DT)


def evaluate(stack, batch, words, theta, site, params, mode, coef=None):
    sign = start(words)
    w, head = params
    scores = []
    for frame in batch.frames:
        mask = conflict(frame)
        v = frame.reports[:, 0].clone()
        if mask.any():
            f = a.pick(frame, mask)._replace(sign=sign[mask] * theta)
            if mode == "bit":
                z = a.follow(f.reports, f.sign)
            elif mode in ("add", "joint"):
                z = a.linear(f, mode == "joint") @ coef
            else:
                if mode == "reverse":
                    f = f._replace(sign=-f.sign)
                at = None if mode in ("remove", "base") else site
                x = hidden(stack, f, at, w, mode == "exact")
                z = read(x, f.reports, head)
            v[mask] = z
        sign = choose(v)
        scores.append(v)
    return torch.stack(scores, 1)


def fit(stack, train, valid, seed):
    theta = learn_theta(train)
    flat = join(build(stack, train.words).frames, theta * prior_labels(train))
    y = train.truth.T.reshape(-1)
    val = build(stack, valid.words)
    param = {
        key: fit_gate(stack, flat, y, *key, seed) for key in (*OPTIONS, (None, True))
    }
    hits = {
        key: int(
            (
                choose(
                    evaluate(
                        stack, val, valid.words, theta, key[0], param[key], "write"
                    )
                )
                == valid.truth
            ).sum()
        )
        for key in OPTIONS
    }
    keep = conflict(flat)
    heads = {
        k: a.ridge(a.linear(flat, k == "joint")[keep], (y[keep] + 1) / 2)
        for k in ("add", "joint")
    }
    return theta, max(hits, key=hits.get), param, hits, heads


def predict(stack, model, words):
    theta, choice, param, _, heads = model
    batch = build(stack, words)
    predictions = {}
    for mode in ("write", "remove", "reverse", "base", "exact", "bit", "add", "joint"):
        key = (None, True) if mode == "base" else choice
        predictions[mode] = evaluate(
            stack, batch, words, theta, key[0], param[key], mode, heads.get(mode)
        )
    for key in OPTIONS:
        predictions[str(key)] = evaluate(
            stack, batch, words, theta, key[0], param[key], "write"
        )
    seq = torch.cat(
        (
            stack.ctx.prefix.expand(len(words), -1, -1),
            stack.ctx.net.w["model.embed_tokens.weight"][words],
        ),
        1,
    )
    ref, _ = g.o.reference(stack.ctx, stack.nets[-1], seq)
    cache_error = g.cache_error(batch.saved, ref)
    err = float((predictions["exact"] - predictions["write"]).abs().max())
    if not all(torch.isfinite(v).all() for v in predictions.values()):
        raise ArithmeticError("invalid score")
    return predictions, cache_error, err


def metrics(pred, data):
    p = reports(data.words)
    mask = p[:, :, 0] != p[:, :, 1]
    hits = {k: choose(v) == data.truth for k, v in pred.items()}
    best = hits["write"]
    out = {}
    for mode, h in hits.items():
        gap = best.long() - h.long()
        previous_error = torch.cat((torch.zeros_like(h[:, :1]), ~h[:, :-1]), 1)
        out[mode] = {
            "hits": int(h.sum()),
            "conflict": int((h & mask).sum()),
            "last": int(h[:, -1].sum()),
            "all": int(h.all(1).sum()),
            "fixed": int((gap > 0).sum()),
            "lost": int((gap < 0).sum()),
            "prev_wrong_conflict": int((previous_error & mask).sum()),
            "carry_error": int((previous_error & mask & ~h).sum()),
            "prev_right_conflict": int((~previous_error & mask).sum()),
            "new_error": int((~previous_error & mask & ~h).sum()),
            "max_trajectory": int(gap.sum(1).max()),
            "time": h.long().sum(0).tolist(),
        }
    return {"n": data.truth.numel(), "disagreements": int(mask.sum()), "metrics": out}


def summary(rows):
    result = {}
    for k in rows[0]["metrics"]:
        seq = [row["metrics"][k] for row in rows]
        gap = [v["fixed"] - v["lost"] for v in seq]
        result[k] = {
            j: sum(v[j] for v in seq)
            for j in seq[0]
            if j not in ("max_trajectory", "time")
        }
        result[k].update(
            leave_history=sum(gap) - max(v["max_trajectory"] for v in seq),
            leave_net=sum(gap) - max(gap),
            time=[sum(terms) for terms in zip(*(v["time"] for v in seq), strict=True)],
        )
    return {
        "total": sum(r["n"] for r in rows),
        "disagreements": sum(r["disagreements"] for r in rows),
        "metrics": result,
        "cache_error": max(r["cache_error"] for r in rows),
        "expanded_error": max(r["expanded_error"] for r in rows),
    }


def run(seed):
    stack = t.make(seed)
    truth_theta = 1 if seed % 2 else -1
    model = fit(
        stack,
        draw(seed + 10, truth_theta, 128, 16),
        draw(seed + 20, truth_theta, 64, 20),
        seed + 30,
    )
    test = draw(seed + 40, truth_theta, 256, 24)
    pred, cache_error, err = predict(stack, model, test.words)
    return {
        "seed": seed,
        "theta": truth_theta,
        "estimated": model[0],
        "choice": str(model[1]),
        "valid": {str(k): v for k, v in model[3].items()},
        "cache_error": cache_error,
        "expanded_error": err,
        **metrics(pred, test),
    }


if __name__ == "__main__":
    t.setup()
    rows = [run(s) for s in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": summary(rows)}, sort_keys=True, allow_nan=False
        )
    )
