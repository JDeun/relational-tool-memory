"""HARLEQUIN. Learn how signed reports update an internal low-rank subspace."""

import json
from typing import NamedTuple

import rtm_repair_memodaydory_magpie as m
import torch
from torch import nn

k = m.k
DT = k.DT
SEEDS = range(1865101, 1865107)
RANKS = (2, 3, 4, 6)
LAGS = (0, 6, 18)
N = 512
T = 15


class Data(NamedTuple):
    words: torch.Tensor
    truth: torch.Tensor


def generate(seed, n, start):
    rng = torch.Generator().manual_seed(seed)
    truth = 2 * torch.randint(2, (n, 3), generator=rng) - 1
    cond = torch.arange(3).repeat_interleave(5)
    source = torch.tensor([0, 0, 0, 1, 1]).repeat(3)
    same = torch.randint(16, (n, T), generator=rng) < torch.where(source == 0, 12, 5)
    sign = truth[:, cond] * (2 * same.long() - 1)
    reports = 4 * cond + 2 * source + (sign > 0).long()
    order = torch.rand(n, T, generator=rng).argsort(dim=1, stable=True)
    prefix = torch.randint(start, start + 8, (n, 1), generator=rng)
    noise = torch.randint(12, (n, max(LAGS)), generator=rng)
    return Data(torch.cat((prefix, reports.gather(1, order), noise), 1), truth)


def counts(words):
    return torch.nn.functional.one_hot(words[:, 1 : T + 1], 12).sum(1).to(DT)


class Fit(NamedTuple):
    updates: torch.Tensor
    decoder: torch.Tensor
    bias: torch.Tensor
    losses: list


def train(stack, seed, r, train_data):
    torch.manual_seed(seed + 300 + r)
    encoder = nn.Sequential(
        nn.Linear(8, 16, dtype=DT), nn.Tanh(), nn.Linear(16, r, dtype=DT)
    )
    read = nn.Linear(r, 3, dtype=DT)
    optim = torch.optim.Adam([*encoder.parameters(), *read.parameters()], lr=0.02)
    embedding = stack.ctx.net.w["model.embed_tokens.weight"][:12].detach()
    design = counts(train_data.words)
    labels = (train_data.truth.to(DT) + 1) / 2
    loss_fn = nn.BCEWithLogitsLoss()
    losses = []
    for step in range(240):
        optim.zero_grad(set_to_none=True)
        loss = loss_fn(read(design @ encoder(embedding)), labels)
        if step in (0, 119, 239):
            losses.append(float(loss.detach()))
        loss.backward()
        optim.step()
    return Fit(
        encoder(embedding).detach(), read.weight.detach().T, read.bias.detach(), losses
    )


def support(design):
    pairs = design.reshape(-1, 3, 2, 2)
    return pairs[:, :, :, 1] - pairs[:, :, :, 0]


def odds(training):
    design = counts(training.words)
    total = design.reshape(-1, 3, 2, 2).sum((0, 1, 3))
    excess = (support(design) * training.truth[:, :, None]).sum((0, 1))
    return torch.log((total + excess + 2) / (total - excess + 2))


def controls(training, test_words):
    x, y = counts(training.words), training.truth.to(DT)
    v = counts(test_words)
    mx, my = x.mean(0), y.mean(0)
    a = x - mx
    coef = torch.linalg.solve(a.T @ a + torch.eye(12, dtype=DT) / 10000, a.T @ (y - my))
    known = torch.tensor([3, 5 / 11], dtype=DT).log()
    return {
        "odds": support(v) @ odds(training),
        "oracle": support(v) @ known,
        "ridge": (v - mx) @ coef + my,
    }


def interpret(fit):
    # Change in all three output logits when just one report changes sign.
    q = (fit.updates @ fit.decoder).reshape(3, 2, 2, 3)
    delta = q[:, :, 1] - q[:, :, 0]
    self_mask = torch.eye(3, dtype=torch.bool)[:, None].expand_as(delta)
    return {
        "sign_effects": delta.tolist(),
        "cross_max": float(delta[~self_mask].abs().max()),
        "oriented": int(
            (delta[self_mask].reshape(3, 2) * torch.tensor([1, -1]) > 0).sum()
        ),
    }


def drive(stack, words, idx, updates, mode):
    cache = m.advance(stack, k.t.expand(stack.prev[0], len(words)), words[:, 0])
    if mode != "base":
        cache = m.patch(cache, idx, torch.zeros((len(words), len(idx)), dtype=DT))
    frames = {}
    for i, word in enumerate(words[:, 1:].T):
        keep = mode == "guard" or (mode == "once" and i < T)
        if keep:
            value = m.slots(cache, idx)
            if i < T:
                value += updates[word] * m.STEP
        cache = m.advance(stack, cache, word)
        if keep:
            cache = m.patch(cache, idx, value)
        lag = i + 1 - T
        if lag in LAGS:
            frames[lag] = cache
    return frames


def read(fit, z):
    return z @ fit.decoder + fit.bias


def sequential(words, updates):
    z = torch.zeros((len(words), updates.size(1)), dtype=DT)
    for col in words[:, 1 : T + 1].T:
        z += updates[col]
    return z


def compare(current, other, truth):
    before = m.classify(other) == truth
    after = m.classify(current) == truth
    return {
        "fix": int((after & ~before).sum()),
        "loss": int((before & ~after).sum()),
        "different": int((before != after).sum()),
        "max_error": m.gap(current, other),
    }


@torch.no_grad()
def audit(stack, idx, fit, baseline, test, external):
    words = test.words
    protected = drive(stack, words, idx, fit.updates, "guard")
    single = drive(stack, words, idx, fit.updates, "once")
    direct = read(fit, sequential(words, fit.updates))
    compact = read(fit, counts(words) @ fit.updates)
    result = {}
    for lag in LAGS:
        g = protected[lag]
        z = m.slots(g, idx) / m.STEP
        paths = {
            "guard": read(fit, z),
            "once": read(fit, m.slots(single[lag], idx) / m.STEP),
            "removed": read(fit, torch.zeros_like(z)),
            "reversed": read(fit, -z),
            "direct": direct,
            "compact": compact,
            **external,
        }
        result[lag] = {
            "metrics": {
                name: m.metrics(m.classify(p), test.truth) for name, p in paths.items()
            },
            "versus": {
                name: compare(paths["guard"], p, test.truth)
                for name, p in paths.items()
                if name != "guard"
            },
            "state_gap": m.gap(g.state, baseline[lag].state),
        }
    return {
        "losses": fit.losses,
        "effects": interpret(fit),
        "slots": idx.tolist(),
        "lags": result,
    }


def order(energy):
    return energy.argsort(stable=True)[: max(RANKS)]


def allocation(stack, tokens):
    # MAGPIE's fixed three cells cover only two of the four ranks.
    cache = k.t.expand(stack.prev[0], len(tokens))
    energy = torch.zeros(24, dtype=DT)
    for word in tokens.T:
        cache = m.advance(stack, cache, word)
        energy += cache.state.flatten(1).square().mean(0)
    return order(energy)


def run(seed):
    stack = k.t.make(seed)
    training = generate(seed + 100, N, 16)
    idx = allocation(stack, training.words)
    models = {r: train(stack, seed, r, training) for r in RANKS}
    test = generate(seed + 200, N, 24)
    external = controls(training, test.words)
    base = drive(stack, test.words, None, None, "base")
    return {r: audit(stack, idx[:r], models[r], base, test, external) for r in RANKS}


def summarize(rows):
    keys = rows[0]["metrics"]

    def total(key):
        return {
            m: sum(row["metrics"][key][m] for row in rows) for m in ("hits", "joint")
        } | {
            "each": [
                sum(z)
                for z in zip(
                    *(row["metrics"][key]["each"] for row in rows), strict=True
                )
            ]
        }

    metrics = {key: total(key) for key in keys}
    out = {}
    for key in rows[0]["versus"]:
        v = [row["versus"][key] for row in rows]
        gap = [a["fix"] - a["loss"] for a in v]
        out[key] = {m: sum(a[m] for a in v) for m in ("fix", "loss", "different")} | {
            "max_error": max(a["max_error"] for a in v),
            "min_leave_one": sum(gap) - max(gap),
        }
    return {
        "metrics": metrics,
        "versus": out,
        "state_gap": max(row["state_gap"] for row in rows),
    }


if __name__ == "__main__":
    k.t.setup()
    cases = {seed: run(seed) for seed in SEEDS}
    summary = {
        r: {lag: summarize([z[r]["lags"][lag] for z in cases.values()]) for lag in LAGS}
        for r in RANKS
    }
    print(
        json.dumps(
            {"cases": cases, "summary": summary}, sort_keys=True, allow_nan=False
        )
    )
