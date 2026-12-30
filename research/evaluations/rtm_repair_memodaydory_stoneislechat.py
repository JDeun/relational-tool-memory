"""Paired training: inject the same belief before, between or after two delta layers."""

import json

import numpy as np
import rtm_repair_memodaydory_rainwillowtern as t
import torch
from rtm_repair_memodaydory_rainwillowtern import a, m, r, z

SEEDS = range(252301001, 252301005)
ARMS = ("memory", "direct", "mid", "late", "analytic", "drop", "scrambled", "now")
H = 8


def collect(seed, block, k, counts):
    prior = z.law(counts[k % 2])
    rows = []
    for board, scout, s in t.release(seed, block, k):
        i, mat, choices, pool, (x, y) = z.request(prior, board, scout, s)
        sign = t.e.polarity(board.options[i])
        rows.append(
            (
                board,
                s,
                i,
                mat,
                choices,
                pool,
                sign,
                np.array([1.0, board.flag, x, y, *mat.flatten()]),
            )
        )
    return rows


def prepare(traces, mode="normal"):
    xs, rels, base = [], [], []
    for stream in traces:
        state = t.start()
        signs = []
        row = []
        for n, (_, _, _, mat, _, _, sign, x) in enumerate(stream):
            rel = state.sum(0).reshape(-1)
            p = t.mode(state)[:, None] * mat
            p = p.flatten() / p.sum()
            row.append((x, rel, p))
            if mode == "scrambled" and n >= 3:
                sign = stream[n - 3 + 2 - 2 * (n % 3)][6]
            if mode == "repair" and n in (3, 9, 15):
                sign = 1 - sign
            signs.append(sign)
            state = t.advance(state, mat.sum(1), n, signs)
        u, v, w = zip(*row, strict=True)
        xs.append(u)
        rels.append(v)
        base.append(w)
    return tuple(
        torch.tensor(np.stack(z, axis=1), dtype=torch.float64) for z in (xs, rels, base)
    )


def training(seed, counts):
    traces = [collect(seed, j, k, counts) for j in range(4) for k in range(8)]
    data = prepare(traces)
    ys = []
    for stream in traces:
        labels = []
        for _, s, _, _, out, pool, _, _ in stream:
            preds = {i: out[row.argmax()] for i, row in enumerate(pool)}
            grade = s.grade(preds)
            labels.append([int(all(grade[i])) for i in range(8)])
        ys.append(labels)
    return data, torch.tensor(np.stack(ys, axis=1), dtype=torch.float64)


def init(seed):
    rng = a.stream(seed, 10, 0)
    return tuple(
        rng.normal(0, 0.20, shape)
        for shape in [(12, H), (12, H), (2, H, 3 * H + 2), (H, 8)]
    )


def layer(x, S, W, external):
    p = x @ W
    k, q, v, gate = p.split((H, H, H, 2), dim=1)
    k = k / torch.sqrt(1.0 + k.square().sum(1, keepdim=True))
    q = q / torch.sqrt(1.0 + q.square().sum(1, keepdim=True))
    decay, beta = gate.sigmoid().unbind(1)
    base = (0.5 + 0.5 * decay[:, None, None]) * S
    key = k.unsqueeze(-1)
    add = beta[:, None, None] * key
    if external:
        matrix = torch.eye(H, dtype=x.dtype) - add @ key.transpose(1, 2)
        S = matrix @ base + add @ v[:, None, :]
    else:
        S = base + add @ (v[:, None, :] - key.transpose(1, 2) @ base)
    res = (q[:, None, :] @ S).squeeze(1)
    return torch.tanh(x + res), S, torch.cat([k, q], 1)


def forward(data, params, site, external=False, record=False):
    x, w, p = data
    U, V, W, R = params
    x = x @ U
    rel = w @ V
    S = [torch.zeros((p.shape[1], H, H), dtype=x.dtype) for _ in range(2)]
    logits = []
    states = []
    for j, u in enumerate(x):
        for n in range(2):
            if site == n:
                u = u + rel[j]
            u, S[n], keys = layer(u, S[n], W[n], external)
        if site == 2:
            u = u + rel[j]
        logits.append(u @ R)
        if record:
            states.append((torch.stack(S).clone(), keys.clone()))
    raw = torch.stack(logits)
    weights = (raw - raw.amax(-1, keepdim=True)).exp() * p
    return weights / weights.sum(-1, keepdim=True), states


@torch.enable_grad()
def fit(data, y, initial, site, steps=24):
    params = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in initial]
    moment = [torch.zeros_like(p) for p in params]
    power = [torch.zeros_like(p) for p in params]
    for j in range(1, steps + 1):
        prob, _ = forward(data, params, site)
        loss = -(prob * y).sum(-1).log().mean()
        assert loss.isfinite().item()
        loss.backward()
        with torch.no_grad():
            for p, u, v in zip(params, moment, power, strict=True):
                g = p.grad + 0.001 * p
                u.mul_(0.9).add_(g, alpha=0.1)
                v.mul_(0.999).addcmul_(g, g, value=0.001)
                p.addcdiv_(
                    u / (1 - 0.9**j), (v / (1 - 0.999**j)).sqrt() + 1e-8, value=-0.018
                )
                p.grad = None
    return tuple(p.detach() for p in params)


def revised(traces, data, net, site, initial):
    baseline, states = initial
    changed = []
    for mode in ("repair", "normal", "repair", "normal"):
        x = prepare(traces, mode)
        y, log = forward(x, net, site, record=True)
        if mode == "normal":
            assert torch.equal(y, baseline)
            for orig, again in zip(states, log, strict=True):
                assert all(torch.equal(s, t) for s, t in zip(orig, again, strict=True))
        changed.append((y, log))
    assert torch.equal(changed[0][0], changed[2][0])
    assert all(
        torch.equal(x, y)
        for row, other in zip(changed[0][1], changed[2][1], strict=True)
        for x, y in zip(row, other, strict=True)
    )
    return changed[0][0]


def validate(seed, counts, nets):
    traces = [collect(seed, 4, k, counts) for k in range(8)]
    data = prepare(traces)
    first, second, last = nets
    p, states = forward(data, first, 0, record=True)
    ref, replayed = forward(data, first, 0, external=True, record=True)
    torch.testing.assert_close(p, ref, rtol=0, atol=1e-12)
    for (x, _), (y, _) in zip(states, replayed, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-12)
    off, blank = forward(data, first, -1, record=True)
    scrambled = prepare(traces, "scrambled")
    scores = {
        "memory": p,
        "direct": ref,
        "mid": forward(data, second, 1)[0],
        "late": forward(data, last, 2)[0],
        "analytic": data[-1],
        "drop": off,
        "scrambled": forward((data[0], scrambled[1], data[-1]), first, 0)[0],
    }
    broken = revised(traces, data, first, 0, (p, states))
    result = []
    for k, stream in enumerate(traces):
        pending = []
        for n, (_, s, i, mat, out, pool, _, _) in enumerate(stream):
            answers = {
                name: z.choose(out, pool, q[n, k].numpy()) for name, q in scores.items()
            }
            answers["now"] = z.choose(out, pool, mat)
            assert answers["memory"] == answers["direct"]
            test = n in (6, 12, 18)
            changed = test and answers["memory"] != z.choose(
                out, pool, broken[n, k].numpy()
            )
            keys = (states[n][1][k] - blank[n][1][k]).abs().max().item()
            diag = {
                "revision": int(test),
                "restored": int(changed),
                "keys": int(keys > 1e-10),
            }
            pending.append((s, answers, {name: i for name in ARMS}, diag))
        result.append(vfinish(pending, r.split(seed, 4, k)))
    return result


def vfinish(pending, cut):
    return t.v.finish(pending, ARMS, cut)


def batch(seed):
    counts = m.train(seed, z.Clock)
    data, y = training(seed, counts)
    initial = init(seed)
    nets = [fit(data, y, initial, i) for i in range(3)]
    return validate(seed, counts, nets)


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
