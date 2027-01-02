"""Certify stability in answer space under perturbations of the hidden state."""

import json

import numpy as np
import rtm_repair_memodaydory_fernridgeauk as c
import torch
from rtm_repair_memodaydory_fernridgeauk import b, m, t, z
from rtm_repair_memodaydory_rainwillowtern import a, direction, e, r, v

SEEDS = range(253101001, 253101005)
ARMS = (
    "memory",
    "direct",
    "off",
    "write",
    "frozen",
    "late",
    "output",
    "gate",
    "analytic",
    "now",
)
EPS = 1e-12


def query(rng, j, restricted):
    while True:
        q = z.make(rng, j, (2020, 2026), a.TEST, 2)
        if not restricted or q.local.hour == 12:
            return q


def release(seed, block, k):
    noon = a.stream(seed, 81 + block, k)
    links = a.wiring(seed)[0]
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        old, now = a.draw(rw, k % 2, links)
        history = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, *other = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        desired = direction(signs, action.integers(2), k // 2 % 2)
        choices = []
        for cell in other:
            for _ in range(128):
                q = z.make(right, cell, (2018, 2020), a.TRAIN, 1)
                if e.polarity(q) == desired:
                    choices.append(q)
                    break
        assert len(choices) == 3
        restricted = bool(noon.integers(2))
        final = tuple(query(last, j, restricted) for j in (x, y))
        keys = [(int(t), mode) for t in now]
        s = v.Endpoint(z.Clock, None, keys, scout, tuple(choices), final)
        yield a.Board(k % 2, history, tuple(choices), final), scout, s
        selected = s.calls["same"][1][0]
        signs.append(e.polarity(choices[selected]))
        assigned = orientation ^ int(k >= 4 and n + 1 >= cut)
        probability = 0.42 if n < lag else e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < probability:
            mode ^= 1


def collect(seed, block, k, counts):
    prior = z.law(counts[k % 2])
    rows = []
    for board, scout, s in release(seed, block, k):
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


def streams(seed, counts):
    return [collect(seed, j, k, counts) for j in range(4) for k in range(8)]


def labels(traces):
    labels = []
    for stream in traces:
        answers = [
            {i: out[row.argmax()] for i, row in enumerate(pool)}
            for _, _, _, _, out, pool, _, _ in stream
        ]
        rows = []
        for (_, s, *_), preds in zip(stream, answers, strict=True):
            hit = s.grade(preds)
            rows.append([int(all(hit[j])) for j in range(8)])
        labels.append(rows)
    return torch.tensor(np.stack(labels, axis=1), dtype=torch.float64)


def rank(p):
    return int(np.argmax(p >= p.max() - EPS))


def gap(p):
    return float(np.diff(np.sort(p)[-2:])[0])


def certificate(p, q):
    delta = np.max(np.abs(p - q))
    cert = gap(p) > 2 * delta + EPS
    changed = rank(p) != rank(q)
    assert not (cert and changed)
    return {
        "stable": int(cert),
        "changed": int(changed),
        "near": int(gap(p) <= 0.05),
        "smallmove": int(delta <= 0.01),
    }


def threshold(traces, y, off, on):
    candidates = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.4, 1])
    hits = np.zeros(7, int)
    for k, stream in enumerate(traces):
        for n, (_, _, _, _, _, pool, _, _) in enumerate(stream):
            base = off[n, k].numpy() @ pool
            alt = on[n, k].numpy() @ pool
            correct = y[n, k].numpy() @ pool > 0
            hits += np.where(
                gap(base) <= candidates, correct[rank(alt)], correct[rank(base)]
            )
    return float(candidates[hits.argmax()])


def fit(seed, counts):
    trains = streams(seed, counts)
    data = b.prepare(trains)
    y = labels(trains)
    init = b.init(seed)
    B = b.fit(data, y, init, 0)
    late = b.fit(data, y, init, 2)
    front = tuple(q[:, :16] for q in data)
    back = tuple(q[:, 16:] for q in data)
    net = b.fit(
        (front[0], torch.zeros_like(front[1]), front[2]), y[:, :16], init, 0, 16
    )
    g = c.train_gate(back, y[:, 16:], net, 0)
    out = c.train_gate(back, y[:, 16:], net, 2)
    tau = threshold(trains, y, b.forward(data, B, -1)[0], b.forward(data, B, 0)[0])
    return B, late, net, g, out, tau


def batch(seed):
    counts = m.train(seed, z.Clock)
    B, late, net, g, output, tau = fit(seed, counts)
    traces = [collect(seed, 4, k, counts) for k in range(8)]
    data = b.prepare(traces)
    p, states = b.forward(data, B, 0, record=True)
    ref, another = b.forward(data, B, 0, True, True)
    torch.testing.assert_close(p, ref, rtol=0, atol=EPS)
    for pair, other in zip(states, another, strict=True):
        torch.testing.assert_close(pair, other, rtol=0, atol=EPS)
    fault = b.revised(traces, data, B, 0, (p, states))
    off, blank = b.forward(data, B, -1, record=True)
    write, marked = c.forward(data, net, g, 0, record=True)
    frozen, plain = b.forward(data, net, -1, record=True)
    scores = {
        "memory": p,
        "direct": ref,
        "off": off,
        "write": write,
        "frozen": frozen,
        "analytic": data[-1],
        "late": b.forward(data, late, 2)[0],
        "output": c.forward(data, net, output, 2)[0],
    }
    results = []
    for k, stream in enumerate(traces):
        pending = []
        for n, (_, s, i, mat, out, pool, _, _) in enumerate(stream):
            probs = {name: val[n, k].numpy() @ pool for name, val in scores.items()}
            ans = {name: out[rank(row)] for name, row in probs.items()}
            assert ans["memory"] == ans["direct"]
            use = gap(probs["off"]) <= tau
            ans["gate"] = ans["memory" if use else "off"]
            ans["now"] = z.choose(out, pool, mat)
            test = n in (6, 12, 18)
            diag = {
                "revision": int(test),
                "restored": int(
                    test and ans["memory"] != z.choose(out, pool, fault[n, k].numpy())
                ),
                "read": int(use),
            }
            for arm, base, u, w in (
                ("memory", "off", states, blank),
                ("write", "frozen", marked, plain),
            ):
                for name, val in certificate(probs[base], probs[arm]).items():
                    diag[arm + name] = val
                diag[arm + "keys"] = int(
                    (u[n][1][k] - w[n][1][k]).abs().max().item() > 1e-10
                )
            pending.append((s, ans, {key: i for key in ARMS}, diag))
        results.append(v.finish(pending, ARMS, r.split(seed, 4, k)))
    return results


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
