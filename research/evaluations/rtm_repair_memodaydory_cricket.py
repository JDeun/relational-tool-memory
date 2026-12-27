"""CRICKET. Learn a column with teacher forcing, then feed real decisions forward."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_mantis as m
import torch
from torch import nn
from torch.nn import functional as F

t, g, DT = m.t, m.g, m.DT
SEEDS = range(1893101, 1893107)
T = 12
RANK = 32
STEPS = 192


class Examples(NamedTuple):
    words: torch.Tensor
    truth: torch.Tensor


def sample(seed, theta, n, lo, length=T, strong=27):
    rng = torch.Generator().manual_seed(seed)

    def draw(r, *shape):
        return torch.randint(r, (n, *shape), generator=rng)

    outcomes = draw(2, length + 1)
    lead = (2 * outcomes[:, :-1] - 1) * theta == 1
    reliable = outcomes[:, 1:] ^ (draw(32, length) >= strong).long()
    coin = draw(2, length)
    tokens = (
        12 + 2 * torch.where(lead, reliable, coin) + torch.where(lead, coin, reliable)
    )
    words = torch.cat((lo + draw(8, 1), 4 + outcomes[:, :1], tokens), 1)
    return Examples(words, 2 * outcomes[:, 1:].to(DT) - 1)


def prior(words):
    return 2 * words[:, 1].to(DT) - 9


def verified(examples):
    return torch.cat((prior(examples.words)[:, None], examples.truth[:, :-1]), 1)


def pairs(words):
    codes = words[:, 2:] - 12
    return 2 * torch.stack((codes // 2, codes % 2), -1).to(DT) - 1


def learn_rule(examples):
    left, right = pairs(examples.words).unbind(-1)
    vote = (left - right) * verified(examples) * examples.truth
    return 1 if vote.sum() >= 0 else -1


def follow(words, theta):
    p = prior(words)
    out = []
    for pair in pairs(words).unbind(1):
        p = torch.where(theta * p > 0, pair[:, 0], pair[:, 1])
        out.append(p)
    return torch.stack(out, 1)


def prefix(stack, words):
    state = tuple(t.expand(c, len(words)) for c in stack.prev)
    for word in words[:, :2].T:
        x = stack.ctx.net.w["model.embed_tokens.weight"][word]
        nxt = []
        for net, site, c in zip(stack.nets, t.SITES, state, strict=True):
            new, x = m.native(net, site, c, x)
            nxt.append(new)
        state = tuple(nxt)
    return state


def begin(stack, words, u, mode):
    lo, mid, hi = prefix(stack, words)
    if mode == "compact":
        mid = m.Compact(mid.tail, m.remaining(mid.state), prior(words) > 0)
    elif mode == "physical":
        mid = m.commit(mid, prior(words), u)
    elif mode != "clean":
        raise ValueError("invalid start")
    return lo, mid, hi


class TrainRow(NamedTuple):
    old: object
    h1: torch.Tensor
    base: torch.Tensor
    previous: torch.Tensor
    target: torch.Tensor


def training_rows(stack, data):
    # The other columns, layer 0 and layer 2 tail are invariant to the selected
    # post-step write. Replace the first column with the verified prior for fit.
    lo, mid, _ = prefix(stack, data.words)
    saved = []
    for word in data.words[:, 2:].T:
        x = stack.ctx.net.w["model.embed_tokens.weight"][word]
        lo, h1 = m.native(stack.nets[0], 0, lo, x)
        old = mid
        mid, h3 = m.native(stack.nets[1], 2, mid, h1)
        saved.append((old.tail, old.state, h1, h3))
    tail, state, one, three = [torch.cat(xs) for xs in zip(*saved, strict=True)]
    return TrainRow(
        g.cache.Cache(tail, state),
        one,
        three,
        verified(data).T.reshape(-1),
        data.truth.T.reshape(-1),
    )


class Model(NamedTuple):
    u: torch.Tensor
    head: nn.Module


def hard(logit):
    return torch.where(logit >= 0, torch.ones_like(logit), -torch.ones_like(logit))


def train(stack, rows, seed, mode="physical", steps=STEPS):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 100)
    head = nn.Sequential(
        nn.Linear(8 + int(mode == "output"), RANK, dtype=DT),
        nn.Tanh(),
        nn.Linear(RANK, 1, dtype=DT),
    )
    u = nn.Parameter(torch.randn(3, generator=rng, dtype=DT) * 0.04)
    opt = torch.optim.Adam([*head.parameters(), u], lr=0.024)
    for _ in range(steps):
        i = torch.randint(len(rows.target), (128,), generator=rng)
        if mode == "physical":
            old = g.cache.Cache(rows.old.tail[i], rows.old.state[i])
            _, hidden = m.native(
                stack.nets[1], 2, m.commit(old, rows.previous[i], u), rows.h1[i]
            )
        elif mode == "output":
            hidden = torch.cat((rows.base[i], rows.previous[i, None]), 1)
        elif mode == "clean":
            hidden = rows.base[i]
        else:
            raise ValueError("invalid training mode")
        logits = head(hidden).flatten()
        loss = F.softplus(-logits * rows.target[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return Model(u.detach(), head.eval().requires_grad_(False))


def gate(model, multiplier=1):
    def read(x):
        return hard(model.head(x).flatten()) * multiplier

    return read


@torch.no_grad()
def trace(stack, words, model, mode="physical", edit=-1, checkpoint=None):
    if checkpoint is None:
        state, offset = begin(stack, words, model.u, mode), 0
    else:
        state, offset = checkpoint
    out = []
    for j in range(offset, words.size(1) - 2):
        record = m.step(
            stack,
            state,
            words[:, 2 + j],
            model.u,
            gate(model, -1 if j == edit else 1),
            mode,
        )
        state = record.saved
        out.append(record)
    return out


def outputs(history):
    return torch.stack([x.m for x in history], 1)


def score_late(clean, words, model):
    p = prior(words)
    result = []
    for row in clean:
        p = gate(model)(torch.cat((row.h3, p[:, None]), 1))
        result.append(p)
    return torch.stack(result, 1)


def compare(current, other, u):
    rows = [m.metrics(x, y, u) for x, y in zip(current, other, strict=True)]
    return m.summary(rows)


@torch.no_grad()
def predict(stack, words, fit, theta):
    model = fit["physical"]
    clean = trace(stack, words, fit["clean"], "clean")
    main = trace(stack, words, model)
    compact = trace(stack, words, model, "compact")
    scores = {
        "write": outputs(main),
        "folded": outputs(compact),
        "clean": outputs(clean),
        "output": score_late(clean, words, fit["output"]),
        "rule": follow(words, theta),
    }
    for label, sign in (("zero", 0), ("opposite", -1)):
        scores[label] = outputs(trace(stack, words, model._replace(u=model.u * sign)))
    return scores, {
        k: compare(main, x, model.u) for k, x in (("folded", compact), ("clean", clean))
    }


def grade(scores, data):
    reports = pairs(data.words)
    agree = reports[:, :, 0] == reports[:, :, 1]
    best = scores["write"] == data.truth
    result = {}
    for k, s in scores.items():
        hit = s == data.truth
        gap = (best.long() - hit.long()).sum(1)
        result[k] = {
            "hits": int(hit.sum()),
            "last": int(hit[:, -1].sum()),
            "joint": int(hit.all(1).sum()),
            "fixed": int((best & ~hit).sum()),
            "lost": int((~best & hit).sum()),
            "agree": int((agree & hit).sum()),
            "conflict": int((~agree & hit).sum()),
            "max_advantage": int(gap.max()),
        }
    return {
        "rows": len(data.words),
        "n": data.truth.numel(),
        "agreement": int(agree.sum()),
        "metrics": result,
    }


def run(seed):
    stack = t.make(seed)
    theta = 1 if seed % 2 else -1
    data = sample(seed + 20, theta, 192, 16)
    rows = training_rows(stack, data)
    models = {
        k: train(stack, rows, seed + 40, k) for k in ("physical", "clean", "output")
    }
    estimate = learn_rule(data)
    test = sample(seed + 60, theta, 256, 24)
    scores, cache = predict(stack, test.words, models, estimate)
    return {
        "seed": seed,
        "theta": theta,
        "estimated": estimate,
        "direction": models["physical"].u.tolist(),
        "cache": cache,
        **grade(scores, test),
    }


def summarize(rows):
    result = {}
    for k in rows[0]["metrics"]:
        seq = [row["metrics"][k] for row in rows]
        gaps = [s["fixed"] - s["lost"] for s in seq]
        result[k] = {j: sum(s[j] for s in seq) for j in seq[0] if j != "max_advantage"}
        result[k].update(
            min_leave_net=sum(gaps) - max(gaps),
            min_leave_history=sum(gaps) - max(s["max_advantage"] for s in seq),
        )
    return {
        "metrics": result,
        "cache": {
            k: m.summary([z["cache"][k] for z in rows]) for k in ("folded", "clean")
        },
        **{j: sum(s[j] for s in rows) for j in ("n", "agreement", "rows")},
    }


if __name__ == "__main__":
    t.setup()
    rows = [run(s) for s in SEEDS]
    print(
        json.dumps(
            {"rows": rows, "summary": summarize(rows)}, sort_keys=True, allow_nan=False
        )
    )
