"""Recover the once-only switch constraint through a shared conditional table."""

import json

import numpy as np
import rtm_repair_memodaydory_cloudalderlark as j
import torch
from rtm_repair_memodaydory_cloudalderlark import a, c, f, g, h, m, t, w, z

SEEDS = range(254901001, 254901005)
ARMS = (
    "memory",
    "direct",
    "analytic",
    "same",
    "cross",
    "constant",
    "tied",
    "globalrate",
    "moment",
    "momentown",
    "blind",
    "opposite",
    "late",
    "now",
    "plain",
    "first",
)


def compact(full):
    return full.sum(0), full[0].sum(0)


def mode(state):
    return state[0].sum((0, 1))


def lift(state, alpha):
    joint, pool = state
    ratio = pool / joint.sum(0)
    return joint * (alpha * ratio + (1 - alpha) * pool.sum())


def step(state, ev, signs, alpha):
    joint = state[0]
    n = len(signs) - 1
    joint_obs = joint * ev
    pre = lift(state, alpha) * ev
    hazard = 1 / (26 - (n + 1 - 6)) if n + 1 in t.r.CUTS else 0.0
    moved = pre * hazard
    rates = np.array(
        [
            t.e.TRUE[[signs[n - i], 1 - signs[n - i]]] if n >= i else [0.42, 0.42]
            for i in range(3)
        ]
    )[:, :, None]

    def move(q):
        return (q * (1 - rates) + q[:, :, ::-1] * rates) / joint_obs.sum()

    return move(joint_obs - moved + moved[:, ::-1]), move(pre - moved).sum(0)


def external(state, ev, signs, alpha):
    pre = lift(state, alpha)
    all_mass = np.stack((pre, state[0] - pre))
    assert all_mass.min() >= -1e-12
    return compact(t.advance(all_mass, ev, len(signs) - 1, signs))


def fit_gate(samples):
    numerator = denominator = 0.0
    for trace in samples:
        full = t.start()
        signs = []
        for _, _, _, mat, _, _, action, _ in trace:
            ev = mat.sum(1)
            state = compact(full)
            signs.append(action)
            full = t.advance(full, ev, len(signs) - 1, signs)
            if len(signs) in t.r.CUTS:
                base = step(state, ev, signs, 0.0)[0]
                direction = step(state, ev, signs, 1.0)[0] - base
                numerator += (direction * (full.sum(0) - base)).sum()
                denominator += np.square(direction).sum()
    return float(np.clip(numerator / denominator, 0.0, 1.0)) if denominator else 0.0


def choice(state, alpha, signs, curve, tabs, bits, pool):
    p = mode(state)
    values = g.value(tabs, p, pool)
    if len(signs) < 23:
        for i, (tab, bit) in enumerate(zip(tabs, bits, strict=True)):
            for mat in tab:
                ev = mat.sum(1)
                nxt = step(state, ev, [*signs, bit], alpha)
                values[i] += (p @ ev) * np.interp(mode(nxt)[1], c.GRID, curve)
    return f.rank(values)


def start():
    joint = np.full((3, 2, 2), 1 / 12)
    return joint, joint.sum(0)


def collect(seed, k, counts, alpha, curves):
    state = start()
    signs = []
    rows = []
    for event in g.release(seed, 4, k):
        board, _, _, _, mask = event
        curve = curves[board.flag, 1 - mask[2]]
        row = g.pull(
            z.law(counts[board.flag]),
            event,
            lambda *args, curve=curve, state=state: choice(
                state, alpha, signs, curve, *args
            ),
        )
        signs.append(row[6])
        state = step(state, row[3].sum(1), signs, alpha)
        rows.append(row)
    return rows


def read(stream, alpha, ref=False):
    state = start()
    signs = []
    result = []
    update = external if ref else step
    for mat, pool, sign in stream:
        p = mode(state)
        signs.append(sign)
        state = update(state, mat.sum(1), signs, alpha)
        result.append(
            (g.pick(mat, p, pool), np.concatenate([x.ravel() for x in state]), p)
        )
    return result


def restore(stream, alpha, clean):
    faulty = None
    for damaged in (True, False, True, False):
        trace = [
            (mat, pool, bit ^ int(damaged and n in (3, 9, 15)))
            for n, (mat, pool, bit) in enumerate(stream)
        ]
        rows = read(trace, alpha)
        if damaged and faulty is None:
            faulty = rows
        for (a0, u, v), (b0, p, q) in zip(
            rows, faulty if damaged else clean, strict=True
        ):
            assert (
                a0 == b0 and u.tobytes() == p.tobytes() and v.tobytes() == q.tobytes()
            )
    return faulty


def main_reader(trace, alpha, net):
    stream = h.encode(trace)
    outputs = read(stream, alpha)
    ref = read(stream, alpha, True)
    fault = restore(stream, alpha, outputs)
    ends = {}
    for name, weight in (("tied", 1.0), ("globalrate", 0.0)):
        ends[name] = outputs if weight == alpha else read(stream, weight)
    ends["moment"] = j.predict(stream, net)
    ends["constant"] = j.predict(stream, j.FIXED)
    full = h.exact(stream)
    records = []
    for n, row in enumerate(trace):
        mat, pool, _ = stream[n]
        idx, state, p = outputs[n]
        np.testing.assert_allclose(state, ref[n][1], rtol=0, atol=1e-12)
        raw = mat.ravel() @ pool
        change = (mat * j.POL[:, None]).ravel() @ pool
        weight = np.divide(change, raw, out=np.zeros_like(raw), where=raw > 0)
        res = raw * np.exp(weight * np.arctanh(p[0] - p[1]))
        ids = {
            "memory": idx,
            "direct": ref[n][0],
            "same": full[n][0],
            "opposite": g.pick(mat, p[::-1], pool),
            "late": f.rank(res / res.sum()),
            "now": f.rank(raw),
        }
        ids["blind"] = ids[
            "now"
        ]  # Erasing the whole history is exactly the current-only control.
        ids.update({name: seq[n][0] for name, seq in ends.items()})
        test = n in (6, 12, 18)
        diag = {
            "revision": int(test),
            "restored": int(test and idx != fault[n][0]),
            "close": int(abs(p[1] - full[n][1]) <= 0.01),
            "weight": round(1e6 * alpha) if n == 0 else 0,
        }
        records.append((row, ids, diag))
    return records


def validate(seed, k, counts, alpha, net, curves):
    trace = collect(seed, k, counts, alpha, curves)
    sessions = [main_reader(trace, alpha, net)]
    other, _ = c.plan(seed, k, counts, net, "full", curves)
    stream = h.encode(other)
    alt = read(stream, alpha)
    full = h.exact(stream)
    records = []
    for n, row in enumerate(other):
        mat, pool, _ = stream[n]
        records.append(
            (
                row,
                {
                    "analytic": full[n][0],
                    "cross": alt[n][0],
                    "plain": f.rank(mat.ravel() @ pool),
                },
                {},
            )
        )
    sessions.append(records)
    third = j.collect(seed, k, counts, net, curves)
    sessions.append(
        [
            (row, {"momentown": path[0]}, {})
            for row, path in zip(third, j.predict(h.encode(third), net), strict=True)
        ]
    )
    sessions.append(g.reader(g.policy(seed, 4, k, counts, 0), "first"))
    return g.compare(sessions, ARMS, "analytic", seed, k)


def batch(seed):
    counts = m.train(seed, z.Clock)
    samples = w.training(seed, counts)
    alpha = fit_gate(samples)
    net = j.train(samples)
    curves = c.table(samples, counts)
    return [validate(seed, k, counts, alpha, net, curves) for k in range(8)]


def study(seeds):
    torch.set_num_threads(1)
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
