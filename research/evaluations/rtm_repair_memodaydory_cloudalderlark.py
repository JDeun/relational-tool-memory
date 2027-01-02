"""Retain lag-indexed polarity/mode interactions in twelve recurrent moments."""

import json

import numpy as np
import rtm_repair_memodaydory_foggyhillwren as c
import torch
from rtm_repair_memodaydory_foggyhillwren import a, d, f, g, m, w, z
from rtm_repair_memodaydory_winterivytern import h, t

SEEDS = range(254701001, 254701005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "same",
    "cross",
    "constant",
    "own",
    "delta",
    "deltaown",
    "blind",
    "opposite",
    "late",
    "now",
    "plain",
    "first",
)
FIXED = np.array([-np.log(25.0), 0.0, 0.0, 0.0])
POL = np.array([1.0, -1.0])


def start():
    out = np.zeros((3, 4))
    out[:, 0] = 1 / 3
    return out


def prior(state):
    return 0.5 * (1 + POL * state[:, 2].sum())


def observe(state, x):
    new = state + x * state[:, [2, 3, 0, 1]]
    return new / new[:, 0].sum()


def hazard(moment, x, n, theta):
    if n + 1 not in t.r.CUTS:
        return 0.0
    _, o, y, q = moment.sum(0)
    return 1 / (
        1 + np.exp(-(theta @ np.array([1.0, (n - 11) / 6, abs(x), abs(q - o * y)])))
    )


def step(state, ev, signs, theta, off=False):
    x = (ev[0] - ev[1]) / ev.sum()
    post = observe(state, x)
    n = len(signs) - 1
    prob = hazard(post, x, n, theta)
    mass, orient, mode, cross = post.T
    orient = orient * (1 - 2 * prob)
    cross = cross * (1 - 2 * prob)
    link = (
        np.zeros(3)
        if off
        else 0.76 * np.array([1 - 2 * signs[n - j] if n >= j else 0 for j in range(3)])
    )
    return np.stack(
        (mass, orient, 0.16 * mode + link * cross, 0.16 * cross + link * mode), 1
    )


def compress(state):
    return np.stack(
        (
            state.sum((1, 2)),
            state.sum(2) @ POL,
            state.sum(1) @ POL,
            (state * POL[:, None] * POL).sum((1, 2)),
        ),
        1,
    )


def external(state, ev, signs, theta):
    post = state * ev
    post /= post.sum()
    n = len(signs) - 1
    p = hazard(compress(post), (ev[0] - ev[1]) / ev.sum(), n, theta)
    mixed = (1 - p) * post + p * post[:, ::-1]
    rates = np.array(
        [
            t.e.TRUE[[signs[n - j], 1 - signs[n - j]]] if n >= j else [0.42, 0.42]
            for j in range(3)
        ]
    )[:, :, None]
    return (1 - rates) * mixed + rates * mixed[:, :, ::-1]


@torch.enable_grad()
def train(samples, steps=32):
    streams = list(map(h.encode, samples))
    target = torch.tensor(
        np.stack([[1 - 2 * p for _, p in h.exact(s)] for s in streams], 1),
        dtype=torch.float64,
    )
    evidence = torch.tensor(
        np.stack(
            [[mat[0].sum() - mat[1].sum() for mat, _, _ in s] for s in streams], 1
        ),
        dtype=torch.float64,
    )
    signs = torch.tensor(
        np.stack([[1 - 2 * bit for _, _, bit in s] for s in streams], 1),
        dtype=torch.float64,
    )
    theta = torch.tensor(FIXED, dtype=torch.float64, requires_grad=True)
    first = torch.zeros_like(theta)
    second = torch.zeros_like(theta)
    for j in range(1, steps + 1):
        state = theta.new_tensor(start()).expand(len(streams), -1, -1)
        rows = []
        key = state.new_zeros((len(streams), 3))
        for n, x in enumerate(evidence):
            rows.append(state[:, :, 2].sum(1))
            post = state + x[:, None, None] * state[:, :, [2, 3, 0, 1]]
            post = post / post[:, :, 0].sum(1)[:, None, None]
            mass, orient, mode, cross = post.unbind(2)
            if n + 1 in t.r.CUTS:
                corr = cross.sum(1) - orient.sum(1) * mode.sum(1)
                lp = (
                    theta[0]
                    + theta[1] * (n - 11) / 6
                    + theta[2] * x.abs()
                    + theta[3] * corr.abs()
                )
                ratio = (1 - 2 * lp.sigmoid())[:, None]
                orient = orient * ratio
                cross = cross * ratio
            key = torch.cat([signs[n, :, None], key[:, :2]], 1)
            state = torch.stack(
                (
                    mass,
                    orient,
                    0.16 * mode + 0.76 * key * cross,
                    0.16 * cross + 0.76 * key * mode,
                ),
                2,
            )
        loss = (torch.stack(rows) - target).square().mean()
        assert loss.isfinite()
        loss.backward()
        with torch.no_grad():
            grad = theta.grad
            first.mul_(0.9).add_(grad, alpha=0.1)
            second.mul_(0.999).addcmul_(grad, grad, value=0.001)
            theta.addcdiv_(
                first / (1 - 0.9**j),
                (second / (1 - 0.999**j)).sqrt() + 1e-8,
                value=-0.06,
            )
            theta.grad = None
    return theta.detach().numpy().copy()


def decide(state, theta, signs, curve, tabs, bits, pool):
    p = prior(state)
    values = g.value(tabs, p, pool)
    if len(signs) < 23:
        for j, (tab, bit) in enumerate(zip(tabs, bits, strict=True)):
            for mat in tab:
                ev = mat.sum(1)
                nxt = step(state, ev, [*signs, bit], theta)
                values[j] += (p @ ev) * np.interp(prior(nxt)[1], c.GRID, curve)
    return f.rank(values)


def collect(seed, k, counts, theta, curves):
    trace = []
    state = start()
    signs = []
    for event in g.release(seed, 4, k):
        board, _, _, _, masked = event
        curve = curves[board.flag, 1 - masked[2]]
        law = z.law(counts[board.flag])
        row = g.pull(
            law,
            event,
            lambda *args, state=state, curve=curve: decide(
                state, theta, signs, curve, *args
            ),
        )
        signs.append(row[6])
        state = step(state, row[3].sum(1), signs, theta)
        trace.append(row)
    return trace


def predict(stream, theta, rule="normal"):
    state = np.full((3, 2, 2), 1 / 12) if rule == "ref" else start()
    signs = []
    outputs = []
    for mat, pool, bit in stream:
        p = state.sum((0, 1)) if rule == "ref" else prior(state)
        if rule == "opposite":
            p = p[::-1]
        if rule == "late":
            raw = mat.ravel() @ pool
            delta = (mat * POL[:, None]).ravel() @ pool
            direction = np.divide(delta, raw, out=np.zeros_like(raw), where=raw > 0)
            weights = raw * np.exp(direction * np.arctanh(p[0] - p[1]))
            j = f.rank(weights / weights.sum())
        else:
            j = g.pick(mat, p, pool)
        signs.append(bit)
        if rule == "ref":
            state = external(state, mat.sum(1), signs, theta)
            assert state.min() >= 0 and abs(state.sum() - 1) < 1e-12
            snapshot = compress(state)
        else:
            state = step(state, mat.sum(1), signs, theta, rule == "blind")
            snapshot = state
        outputs.append((j, snapshot, p))
    return outputs


def restore(stream, theta, orig):
    broken = None
    for damage in (True, False, True, False):
        history = [
            (mat, pool, b ^ int(damage and i in (3, 9, 15)))
            for i, (mat, pool, b) in enumerate(stream)
        ]
        values = predict(history, theta)
        if damage and broken is None:
            broken = values
        for (j, s, p), (k, other, q) in zip(
            values, broken if damage else orig, strict=True
        ):
            assert (
                j == k and s.tobytes() == other.tobytes() and p.tobytes() == q.tobytes()
            )
    return broken


def main_reader(trace, theta, net):
    stream = h.encode(trace)
    paths = {
        key: predict(stream, theta, rule)
        for key, rule in (
            ("memory", "normal"),
            ("direct", "ref"),
            ("blind", "blind"),
            ("opposite", "opposite"),
            ("late", "late"),
        )
    }
    paths["constant"] = predict(stream, FIXED)
    paths["delta"] = d.predict(stream, net, "normal")
    truth = h.exact(stream)
    broken = restore(stream, theta, paths["memory"])
    pending = []
    for n, row in enumerate(trace):
        mat, pool, _ = stream[n]
        ids = {key: seq[n][0] for key, seq in paths.items()}
        ids.update(same=truth[n][0], now=f.rank(mat.ravel() @ pool))
        _, moment, p = paths["memory"][n]
        _, ref, q = paths["direct"][n]
        np.testing.assert_allclose(moment, ref, atol=1e-12, rtol=0)
        np.testing.assert_allclose(p, q, atol=1e-12, rtol=0)
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and broken[n][0] != ids["memory"]),
            "close": int(abs(p[1] - truth[n][1]) <= 0.01),
            "adjusted": int(abs(p[1] - paths["constant"][n][2][1]) > 1e-10),
        }
        pending.append((row, ids, diag))
    return pending


def validate(seed, k, counts, theta, net, curves):
    trace = collect(seed, k, counts, theta, curves)
    sessions = [main_reader(trace, theta, net)]
    other, _ = c.plan(seed, k, counts, net, "full", curves)
    stream = h.encode(other)
    small = predict(stream, theta)
    full = h.exact(stream)
    rec = []
    for n, row in enumerate(other):
        mat, pool, _ = stream[n]
        rec.append(
            (
                row,
                {
                    "analytic": full[n][0],
                    "cross": small[n][0],
                    "plain": f.rank(mat.ravel() @ pool),
                },
                {},
            )
        )
    sessions.append(rec)
    fixed = collect(seed, k, counts, FIXED, curves)
    sessions.append(
        [
            (row, {"own": val[0]}, {})
            for row, val in zip(fixed, predict(h.encode(fixed), FIXED), strict=True)
        ]
    )
    delta, _ = c.plan(seed, k, counts, net, "normal", curves)
    sessions.append(
        [
            (row, {"deltaown": val[0]}, {})
            for row, val in zip(
                delta, d.predict(h.encode(delta), net, "normal"), strict=True
            )
        ]
    )
    sessions.append(g.reader(g.policy(seed, 4, k, counts, 0), "first"))
    return g.compare(sessions, ARMS, "analytic", seed, k)


def batch(seed):
    counts = m.train(seed, z.Clock)
    samples = w.training(seed, counts)
    theta = train(samples)
    net = d.train(samples, False)
    curves = c.table(samples, counts)
    return [validate(seed, k, counts, theta, net, curves) for k in range(8)]


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
