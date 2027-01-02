"""Differentiate through the transition selected by observed evidence."""

import json

import numpy as np
import rtm_repair_memodaydory_roseharborjay as b
import torch
from rtm_repair_memodaydory_roseharborjay import a, l, m

SEEDS = range(266501001, 266501005)
INIT = np.zeros((2, 4))
INIT[:, 0] = -np.log(9.0)
DT = torch.float64


def policy(coef):
    def rule(state, ev, signs):
        old = state[0].sum()
        post = state * ev
        cur = post[0].sum() / post.sum()
        x = np.array([1.0, 2 * old - 1, 2 * cur - 1, abs(ev[0] - ev[1]) / ev.sum()])
        return 1 / (1 + np.exp(-(coef @ x)))

    return rule


def pack(traces):
    n = len(traces)
    signs = []
    prepared = []
    for rows in zip(*traces, strict=True):
        ev = torch.tensor(np.stack([x[1] for x in rows]), dtype=DT)
        signs.append(np.array([row[6] for row, _ in rows]))
        vals = []
        for lag in range(3):
            if len(signs) > lag:
                idx = signs[-1 - lag]
                t = b.GRID[:, np.stack([idx, 1 - idx], axis=1)].transpose(1, 0, 2)
            else:
                t = np.broadcast_to(b.GRID.mean(1)[None, :, None], (n, len(b.GRID), 2))
            vals.append(t)
        flip = torch.tensor(np.stack(vals, axis=2), dtype=DT).reshape(
            n, 2, 16, 1, 3, 2, 1
        )
        prepared.append((ev, flip, l.u.hazard(len(signs))))
    return prepared


def cost(data, prior, coef):
    state = (
        torch.tensor(b.start(prior), dtype=DT)
        .unsqueeze(0)
        .expand(len(data[0][0]), -1, -1, -1, -1, -1, -1)
    )
    loss = 0.0
    for ev, q, hazard in data:
        old = state[:, 0].flatten(1).sum(1)
        post = state * ev[:, None, None, None, None, None, :]
        mass = post.flatten(1).sum(1)
        loss = loss - torch.log(mass).mean()
        post = post / mass[:, None, None, None, None, None, None]
        now = post[:, 0].flatten(1).sum(1)
        strength = (ev[:, 0] - ev[:, 1]).abs() / ev.sum(1)
        features = torch.stack(
            (torch.ones_like(old), 2 * old - 1, 2 * now - 1, strength), dim=1
        )
        x, y = torch.sigmoid(features @ coef.T).reshape(-1, 2, 1, 1, 1, 1, 1).unbind(1)
        on, off = post.unbind(1)
        transitioned = torch.stack(
            (on * (1 - x) + off * y, on * x + off * (1 - y)), dim=1
        )
        first, once, repeat = transitioned.unbind(3)
        shift = first * hazard
        half = shift.flip(-2) * 0.5
        flow = torch.stack(
            (first - shift, once + half, 0.6 * repeat + 0.4 * repeat.flip(-2) + half),
            dim=3,
        )
        state = flow * (1 - q) + flow.flip(-1) * q
    return loss


@torch.enable_grad()
def learn(data, prior, context):
    init = torch.tensor(INIT, dtype=DT)
    coef = init.clone()
    for _ in range(12):
        coef.requires_grad_(True)
        obj = cost(data, prior, coef) + 0.01 * ((coef - init) ** 2).sum()
        grad = torch.autograd.grad(obj, coef)[0]
        if not context:
            grad[:, 1:] = 0
        coef = (coef - grad).detach()
    return coef.numpy()


def training(seed):
    counts = l.u.m.train(seed, l.z.Clock)
    prior = np.zeros(16)
    for block in range(2):
        for k in range(8):
            state = l.start()
            signs = []
            for row, ev in l.sample(seed, block, k, counts):
                signs.append(row[6])
                state, mass = l.advance(state, ev, signs)
                prior += np.log(mass)
    traces = [
        l.sample(seed, block, k, counts, m.release)
        for block in (2, 3)
        for k in range(8)
    ]
    return counts, prior, traces


def fit(seed):
    counts, prior, traces = training(seed)
    data = pack(traces)
    weights = [learn(data, prior, context) for context in (True, False)]
    for coef in weights:
        rule = policy(coef)
        ll = sum(
            np.log(b.mode(st) @ ev)
            for trace in traces
            for st, (_, ev) in zip(b.run(trace, prior, rule=rule), trace, strict=True)
        )
        assert (
            abs(float(cost(data, prior, torch.tensor(coef))) + ll / len(traces)) < 1e-10
        )
    return counts, prior, weights


def predict(trace, prior, weights):
    rule = policy(weights[0])
    clean, bad = b.replay(trace, prior, rule)
    ext = b.run(trace, prior, wide=True, rule=rule)
    intercept = b.run(trace, prior, rule=policy(weights[1]))
    static = b.run(trace, prior)

    def extra(n, pred, diag):
        assert np.max(abs(clean[n] - ext[n])) < 1e-11
        diag.update(valid=round(1e9 * clean[n][0].sum()))
        pred.update(
            memory=b.mode(clean[n]),
            constant=b.mode(intercept[n]),
            static=b.mode(static[n]),
        )
        return pred, diag, b.mode(ext[n]), b.mode(bad[n])

    return m.pending(trace, prior, extra)


def batch(seed):
    counts, prior, weights = fit(seed)
    return [
        m.score(
            seed, k, [predict(l.sample(seed, 4, k, counts, m.release), prior, weights)]
        )
        for k in range(8)
    ]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
