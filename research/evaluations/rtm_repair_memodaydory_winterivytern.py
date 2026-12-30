"""Cross a learned direction selector with independent readers on both trajectories."""

import json

import numpy as np
import rtm_repair_memodaydory_clearfenwren as d
import rtm_repair_memodaydory_riverbeechjay as g
import torch
from rtm_repair_memodaydory_clearfenwren import h
from rtm_repair_memodaydory_riverbeechjay import a, f, m, t, z

SEEDS = range(254301001, 254301005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "same",
    "cross",
    "sum",
    "sumown",
    "shared",
    "blind",
    "opposite",
    "late",
    "now",
    "plain",
    "first",
)


def start():
    return np.zeros(7)


def signal(state, net, rule="normal"):
    u, w, _, _ = net
    w = 0 if rule == "blind" else -w if rule == "opposite" else w
    return state[6] * np.tanh(u + w * (state[:3] @ state[3:6]))


def step(state, net, rule, ev, bit):
    u, _, b, c = net
    x = (ev[0] - ev[1]) / ev.sum()
    p = signal(state, net, rule)
    post = (x + p) / (1 + x * p)
    mem = h.write(
        state[:3],
        state[3:6],
        state[6] * post - u,
        1 / (3 * (1 + np.exp(-b))),
        1 / (1 + np.exp(-c)),
        rule,
    )
    return np.array([*mem, 1 - 2 * bit, *state[3:5], post])


def prior(state, net, rule):
    if rule == "full":
        return t.mode(state)
    p = signal(state, net, rule)
    return np.array([0.5 + 0.5 * p, 0.5 - 0.5 * p])


def advance(state, net, rule, ev, signs):
    if rule == "full":
        return t.advance(state, ev, len(signs) - 1, signs)
    return step(state, net, rule, ev, signs[-1])


def power(state, net, rule, signs, tab, bit):
    p = prior(state, net, rule)
    result = 0.0
    for mat in tab:
        ev = mat.sum(1)
        nxt = advance(state, net, rule, ev, [*signs, bit])
        q = prior(nxt, net, rule)
        result += (p @ ev) * (q[0] - q[1]) ** 2
    return result


def select(state, net, rule, signs, tabs, bits, pool):
    values = g.value(tabs, prior(state, net, rule), pool)
    top = np.flatnonzero(values >= values.max() - f.EPS)
    if len(top) == 1 or len(signs) == 23:
        return int(top[0])
    return int(
        top[
            f.rank(
                np.array(
                    [power(state, net, rule, signs, tabs[i], bits[i]) for i in top]
                )
            )
        ]
    )


def collect(seed, block, k, counts, net, rule, selector=select):
    law = z.law(counts[k % 2])
    state = t.start() if rule == "full" else start()
    signs = []
    rows = []
    for event in g.release(seed, block, k):
        row = g.pull(
            law, event, lambda *q, state=state: selector(state, net, rule, signs, *q)
        )
        signs.append(row[6])
        state = advance(state, net, rule, row[3].sum(1), signs)
        rows.append(row)
    return rows


def training(seed, counts):
    traces = []
    for block in range(4):
        for k in range(8):
            law = z.law(counts[k % 2])
            trace = []
            for n, event in enumerate(g.release(seed, block, k)):
                trace.append(
                    g.pull(law, event, lambda *_, n=n, block=block: (n + block) % 3)
                )
            traces.append(trace)
    return traces


def reader(trace, net, linear, tag):
    stream = h.encode(trace)
    if tag != "sumown":
        delta = d.predict(stream, net, "normal")
        full = h.exact(stream)
    records = []
    if tag == "memory":
        ref = d.predict(stream, net, "ref")
        damaged = d.audit(stream, net, delta)
        extras = {
            name: d.predict(stream, net, rule)
            for name, rule in (
                ("shared", "sum"),
                ("blind", "blind"),
                ("opposite", "opposite"),
                ("late", "late"),
            )
        }
        extras["sum"] = d.predict(stream, linear, "sum")
        state = start()
    if tag == "sumown":
        acc = d.predict(stream, linear, "sum")
    for n, row in enumerate(trace):
        mat, pool, bit = stream[n]
        current = f.rank(mat.ravel() @ pool)
        diag = {}
        if tag == "memory":
            j, w, q = delta[n]
            np.testing.assert_allclose(w, ref[n][1], rtol=0, atol=1e-12)
            np.testing.assert_allclose(q, ref[n][2], rtol=0, atol=1e-12)
            state = step(state, net, "normal", mat.sum(1), bit)
            np.testing.assert_allclose(state, w, rtol=0, atol=1e-12)
            ids = {name: results[n][0] for name, results in extras.items()}
            ids.update(memory=j, direct=ref[n][0], same=full[n][0], now=current)
            test = n in (6, 12, 18)
            diag = {"revision": int(test), "restored": int(test and j != damaged[n][0])}
        elif tag == "analytic":
            ids = {"analytic": full[n][0], "cross": delta[n][0], "plain": current}
        else:
            assert tag == "sumown"
            ids = {"sumown": acc[n][0]}
        records.append((row, ids, diag))
    return records


def validate(seed, k, counts, net, linear):
    sessions = [
        reader(collect(seed, 4, k, counts, theta, rule), net, linear, name)
        for theta, rule, name in (
            (net, "normal", "memory"),
            (net, "full", "analytic"),
            (linear, "sum", "sumown"),
        )
    ]
    sessions.append(g.reader(g.policy(seed, 4, k, counts, 0), "first"))
    return g.compare(sessions, ARMS, "analytic", seed, k)


def fit(seed):
    counts = m.train(seed, z.Clock)
    samples = training(seed, counts)
    return counts, d.train(samples, False), d.train(samples, True)


def batch(seed):
    params = fit(seed)
    return [validate(seed, k, *params) for k in range(8)]


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
