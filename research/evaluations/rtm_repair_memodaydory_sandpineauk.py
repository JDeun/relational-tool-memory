"""Backpropagate an estimated probe value from randomized logged choices."""

import json

import numpy as np
import rtm_repair_memodaydory_brightgrovechat as old
import torch
from rtm_repair_memodaydory_aspenglenrail import g, l, z
from rtm_repair_memodaydory_pearldunefinch import (
    KINDS,
    a,
    b,
    c,
    d,
    h,
    m,
    paired,
    scenario,
)
from rtm_repair_memodaydory_pineislepipit import DT, INIT

SEEDS = range(268501001, 268501007)


def explore(seed, block, k, counts):
    rng = a.stream(seed, 96 + block, k)
    trace = []
    menu = []
    for event in h.release(seed, block, k):

        def select(tabs, bits, pool):
            menu.append(
                np.stack([tabs[:, :, 0] @ pool[:4], tabs[:, :, 1] @ pool[4:]], axis=2)
            )
            return int(rng.integers(3))

        row = l.h.pull(z.law(counts[event[0].flag]), event, select)
        ev = menu[-1][row[2], int(row[7][3])].sum(1)
        assert np.max(abs(ev / ev.sum() - row[3].sum(1))) < 1e-12
        trace.append((row, ev))
    return trace, menu


def adjusted(values, i, hit):
    ret = values.copy()
    ret[i] += 3 * (hit - values[i])
    return ret


def prepare(seed):
    counts = h.train(seed)
    prior = np.zeros(16)
    for block in range(2):
        for k in range(8):
            state = l.start()
            signs = []
            for row, ev in l.sample(seed, block, k, counts, h.normal):
                signs.append(row[6])
                state, mass = l.advance(state, ev, signs)
                prior += np.log(mass)
    samples = [explore(seed, block, k, counts) for block in (2, 3) for k in range(8)]
    traces = [t for t, _ in samples]
    packed = c.pack(traces)
    guesses = [[row[4][g.pick(row[3], m.OFF, row[5])] for row, _ in t] for t in traces]
    target = old.targets(traces)
    data = []
    for n, (row, y) in enumerate(zip(packed, target, strict=True)):
        menus = []
        returns = []
        for j, (trace, menu) in enumerate(samples):
            r = trace[n][0]
            hit = int(r[1].checked == guesses[j][n])
            base = menu[n].mean(2).max(2).sum(1)
            returns.append(adjusted(base, r[2], hit))
            menus.append(menu[n])
        data.append(
            (
                *row,
                y,
                torch.tensor(np.stack(menus), dtype=DT),
                torch.tensor(np.stack(returns), dtype=DT),
            )
        )
    return counts, prior, traces, data


def cost(data, prior, coef):
    state = (
        torch.tensor(b.start(prior), dtype=DT)
        .unsqueeze(0)
        .expand(len(data[0][0]), -1, -1, -1, -1, -1, -1)
    )
    loss = 0.0
    for ev, q, hazard, target, menu, returns in data:
        prior_mode = state.reshape(len(ev), -1, 2).sum(1)
        value = (menu * prior_mode[:, None, None, :, None]).sum(3).amax(3).sum(2)
        policy = torch.softmax(value / 0.03, dim=1)
        loss = loss - (policy * returns).sum(1).mean()
        old = state[:, 0].flatten(1).sum(1)
        post = state * ev[:, None, None, None, None, None, :]
        mass = post.flatten(1).sum(1)
        post = post / mass[:, None, None, None, None, None, None]
        pred = post.reshape(len(ev), -1, 2).sum(1)
        prob = (pred * target).sum(1)
        loss = loss - torch.log(prob.clamp_min(1e-14)).mean()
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


def fit(seed):
    counts, prior, traces, data = prepare(seed)
    weights = [learn(data, prior, ctx) for ctx in (True, False)]
    reference = c.learn([r[:3] for r in data], prior, True)
    cond = old.learn([r[:4] for r in data], prior, True)
    gaps = []
    estimates = []
    for coef in weights:
        loss = 0.0
        gap = []
        for j, trace in enumerate(traces):
            for n, ((row, ev), st) in enumerate(
                zip(trace, b.run(trace, prior, rule=c.policy(coef)), strict=True)
            ):
                p = b.mode(st)
                pred = row[3] * p[:, None]
                probs = pred.ravel() @ row[5] / pred.sum()
                menu = data[n][4][j].numpy()
                values = np.array([sum(max(p @ resp) for resp in tab) for tab in menu])
                gap.append(values.max() - values.min())
                loss -= np.log(max(probs[row[4].index(row[1].checked)], 1e-14))
                loss -= l.soft(values / 0.03) @ data[n][5][j].numpy()
        assert (
            abs(loss / len(traces) - float(cost(data, prior, torch.tensor(coef))))
            < 1e-10
        )
        gaps.append(round(float(np.mean(gap)) * 1e9))
        estimates.append(len(gap))
    return (counts, prior, weights, reference, cond), {"spread": gaps, "n": estimates}


def trial(seed, k, params, kind):
    counts, prior, weights, reference, cond = params
    release = scenario(seed, k, kind)
    logs = [paired(seed, k, params[:3], release, rev) for rev in (False, True)]
    logs.extend(
        d.live(seed, k, counts, prior, c.policy(weights[0]), name, release)
        for name in ("direct", "output", "now")
    )
    intact = True
    for (r, i, stats), (s, j, _), (t, w, _) in zip(*logs[:3], strict=True):
        assert (
            r[2] == t[2] and np.array_equal(r[7], t[7]) and i["memory"] == w["separate"]
        )
        intact = bool(intact and r[2] == s[2])
        stats["prefix"] = int(intact)
        if intact:
            assert (
                np.array_equal(r[7], s[7])
                and i["memory"] == j["context_reader"]
                and i["fixed_reader"] == j["constant"]
            )
    base = d.live(seed, k, counts, prior, c.policy(reference), "memory", release)
    logs.append([(row, {"likelihood": ids["memory"]}, {}) for row, ids, _ in base])
    alt = d.live(seed, k, counts, prior, c.policy(cond), "memory", release)
    logs.append([(row, {"conditional": ids["memory"]}, {}) for row, ids, _ in alt])
    return m.score(seed, k, logs)


def batch(seed, kind, trainer=fit):
    params, info = trainer(seed)
    return [trial(seed, k, params, kind) for k in range(8)], info


def study(seeds, trainer=fit):
    kinds = [KINDS[i % 3] for i in range(len(seeds))]
    records = [
        batch(seed, kind, trainer) for seed, kind in zip(seeds, kinds, strict=True)
    ]
    return {
        "version": a.version(),
        "kinds": kinds,
        "batches": [r[0] for r in records],
        "training": [r[1] for r in records],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
