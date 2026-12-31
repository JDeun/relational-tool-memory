"""Learn a channel gate from relation memory and place it on either side of tanh."""

import json

import numpy as np
import rtm_repair_memodaydory_redhillpipit as j
import torch
from rtm_repair_memodaydory_orchardcoastjay import GROUPS
from rtm_repair_memodaydory_redhillpipit import (
    Endpoint,
    ReadOnly,
    a,
    draw,
    g,
    h,
    l,
    m,
    query,
    r,
    rank,
    t,
    z,
)

SEEDS = range(270101001, 270101009)
KINDS = ("stable", "switch", "again", "return")
B = a.BITS[GROUPS]
LINK = (B[:, :, None] == B[:, None, :]).astype(float)
LEFT, RIGHT = np.triu_indices(4, 1)
DT = torch.float64


def edges(seed, k):
    return int(a.stream(seed, 96, k).integers(6, 11)), int(
        a.stream(seed, 97, k).integers(15, 20)
    )


def release(seed, k, pattern):
    block = 4
    left_edge, right_edge = m.window(seed, block, k)
    turn, latest = edges(seed, k)
    first, second = a.wiring(seed)
    links = first
    cut = r.split(seed, block, k)
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    extra = a.stream(seed, 86 + block, k).random(24)
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = first if pattern == "return" else first[[0, 1, 4, 3, 2, 5]]
        old, now = draw(rw, k % 2, links)
        past = z.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = z.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut or (k >= 4 and n + 1 > cut and extra[n] < 0.4):
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else t.e.TRUE[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if left_edge <= n + 1 < right_edge else prob):
            mode ^= 1


def visible(row, scout, masked):
    board, _, i, _, _, pool, _, (x, y) = row
    cells = np.array(
        [scout.cell, board.options[i].cell, *[q.cell for q in board.final]]
    )
    key = l.h.m.recover(board.history)
    old = int(key[cells[2]]) * 2 + int(key[cells[3]])
    mapping = pool[:4].argmax(1)[old ^ np.arange(4)]
    obs = np.array(
        [1.0, 2 * int(board.flag) - 1, 2 * int(x) - 1, 2 * int(y) - 1, masked[i]], float
    )
    return obs, cells, mapping


def features(known, gm, order=None):
    obs, cells, _ = known
    if order is not None:
        cells = cells[order]
    rel = gm.sum(1) @ LINK[:, cells[LEFT], cells[RIGHT]]
    mode = 1.0 - 2 * gm[:, 1].sum()
    return np.r_[obs, mode, obs[3] * (mode if obs[4] else 1.0)], np.r_[1.0, 2 * rel - 1]


def teach(seed):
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
    samples = []
    traces = []
    for block in (2, 3):
        for k in range(8):
            rows = []
            trace = []
            laws, _ = z.v.c.sharpen(counts[k % 2])
            for n, event in enumerate(h.release(seed, block, k)):
                board, scout, _, _, mask = event

                def cycle(tabs, bits, pool, n=n, block=block):
                    return (n + block) % 3

                raw = l.h.pull(z.law(counts[board.flag]), event, cycle)
                x, y = map(int, raw[7][2:4])
                ev = j.menu(laws, board, scout, x, mask)[:, raw[2], y].sum(-1)
                row = (*raw[:3], ev, *raw[4:7], (x, y))
                rows.append((row, visible(row, scout, mask)))
                # The original trained relation, before any online revision.
                q = z.v.c.sharpen(counts[board.flag])[1][10:]
                trace.append((row, np.asarray(q) @ ev))
            samples.append(rows)
            traces.append(trace)
    gate = h.c.learn(h.c.pack(traces), prior, True)
    params = counts, prior, [gate]
    dataset = []
    for k, rows in enumerate(samples):
        _, state, coef = j.prepare(params, k % 2)
        signs = []
        for row, known in rows:
            x, p = features(known, j.marginal(state))
            dataset.append((x, p, known[-1], row[1], dict(enumerate(row[4]))))
            signs.append(row[6])
            state = j.update(state, row[3], signs, coef)
    data = []
    for x, p, mapping, s, answers in dataset:
        assert not s.done and len(s.calls["same"]) == 2
        hit = s.grade(answers)
        (target,) = [i for i, u in enumerate(mapping) if all(hit[u])]
        data.append((x, p, target))
    X, P, Y = map(np.stack, zip(*data, strict=True))
    assert len(Y) == 384
    return params, (
        torch.tensor(X, dtype=DT),
        torch.tensor(P, dtype=DT),
        torch.tensor(Y, dtype=torch.long),
    )


def start(seed, width=24):
    rng = a.stream(seed, 98, 0)
    return tuple(
        torch.tensor(rng.normal(0, 0.4, shape), dtype=DT)
        for shape in ((7, width), (7, width), (width, 4))
    )


def net(x, p, weights, early):
    w, v, o = weights
    gate = torch.sigmoid(p @ v)
    u = x @ w
    hidden = torch.tanh(u * gate) if early else torch.tanh(u) * gate
    return hidden @ o


@torch.enable_grad()
def fit(data, init, early, forward=net, steps=96):
    X, P, Y = data
    weights = [w.detach().clone().requires_grad_() for w in init]
    opt = torch.optim.Adam(weights, lr=0.03, foreach=False)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = forward(X, P, weights, early)
        torch.nn.functional.cross_entropy(pred, Y).backward()
        opt.step()
    return tuple(w.detach() for w in weights)


def outside(x, p, weights):
    w, v, o = [q.numpy() for q in weights]
    gate = 1 / (1 + np.exp(-np.einsum("...i,ij->...j", p, v)))
    u = np.einsum("...i,ij->...j", x, w)
    return np.tanh(u * gate) @ o


def predict(x, p, weights, early, forward=net):
    return forward(
        torch.as_tensor(x, dtype=DT), torch.as_tensor(p, dtype=DT), weights, early
    ).numpy()


def distribution(logits, mapping):
    vals = np.exp(logits - np.max(logits))
    out = np.zeros(4)
    out[mapping] = vals / vals.sum()
    return out


def read(known, gm, start_gm, order, weights, forward=net, external=outside):
    w, v = weights
    x, p = features(known, gm)
    shuffled = features(known, gm, order)[1]
    locked = features(known, start_gm)[1]
    memory = predict(x, p, w, True, forward)
    direct = external(x, p, w)
    assert np.max(abs(memory - direct)) < 1e-10
    erase = np.r_[1.0, np.full(6, -0.2)]
    invert = np.r_[1.0, -p[1:]]
    logits = {
        "memory": memory,
        "direct": direct,
        "late": predict(x, p, v, False, forward),
        "early_shuffle": predict(x, shuffled, w, True, forward),
        "late_shuffle": predict(x, shuffled, v, False, forward),
        "erased": predict(x, erase, w, True, forward),
        "opposite": predict(x, invert, w, True, forward),
        "fixed": predict(x, locked, w, True, forward),
    }
    return {name: distribution(value, known[2]) for name, value in logits.items()}


def revise(trace, state, coef, weights, broken, forward=net):
    signs = []
    history = []
    for n, (row, known) in enumerate(trace):
        x, p = features(known, j.marginal(state))
        probs = distribution(predict(x, p, weights[0], True, forward), known[2])
        signs.append(row[6] ^ int(broken and n in (3, 9, 15)))
        state = j.update(state, row[3], signs, coef)
        history.append((state, probs))
    return history


def restore(trace, start, coef, weights, reference, forward=net):
    bad = revise(trace, start, coef, weights, True, forward)
    for flag in (False, True, False):
        replay = revise(trace, start, coef, weights, flag, forward)
        for (s, p), (prior_state, q) in zip(
            replay, bad if flag else reference, strict=True
        ):
            assert (
                s.tobytes() == prior_state.tobytes()
                and p.tobytes() == q.tobytes()
                and rank(p) == rank(q)
            )
    return bad


def collect(
    seed, k, pattern, params, weights, forward=net, external=outside, reader=read
):
    laws, initial, coef = j.prepare(params, k % 2)
    state = other = initial
    base = j.marginal(initial)
    trace = []
    ref = []
    records = []
    signs = []
    rng = a.stream(seed, 99, k)
    for event in release(seed, k, pattern):
        board, scout, _, _, mask = event
        gm = j.marginal(state)
        row, _, q = j.transact(event, laws, gm, False)
        x, y = row[7]
        full = np.stack([g.menu(law, board, scout.cell, x, mask) for law in laws])
        explicit = j.votes(full, row[5], j.marginal(other), True)
        assert np.max(abs(q - explicit)) < 1e-11
        i = row[2]
        assert i == rank(explicit.max(2).sum(1))
        known = visible(row, scout, mask)
        preds = reader(known, gm, base, rng.permutation(4), weights, forward, external)
        assert not np.any(explicit[..., 4:])
        preds["analytic"] = explicit[i, y, :4] / explicit[i, y].sum()
        assert rank(preds["memory"]) == rank(preds["direct"])
        signs.append(row[6])
        state = j.update(state, row[3], signs, coef)
        other = j.update(other, full[:, i, y].sum(2), signs, coef, "direct")
        assert np.abs(state - other).sum() < 2e-11
        trace.append((row, known))
        ref.append((state, preds["memory"]))
        records.append((row, preds))
    damaged = restore(trace, initial, coef, weights, ref, forward)
    return records, damaged


def score(seed, k, pattern, records, bad):
    assert len(records) == 24 and all(not row[1].done for row, _ in records)
    keys = tuple(records[0][1])
    items = []
    for n, ((row, preds), (_, broken)) in enumerate(zip(records, bad, strict=True)):
        _, service, i, _, out, _, _, _ = row
        assert len(service.calls) == 1 and len(service.calls["same"]) == 2
        answers = {key: out[rank(vals)] for key, vals in preds.items()}
        result = service.grade({**answers, **dict(enumerate(out))})
        hits = {name: result[name] for name in keys}
        target = np.eye(4)[out.index(service.checked)]
        stats = {
            "brier_" + key: round(1e9 * float(np.sum((p - target) ** 2)))
            for key, p in preds.items()
        }
        stats.update(
            revision=int(n in (6, 12, 18)),
            changed=int(n in (6, 12, 18) and rank(broken) != rank(preds["memory"])),
        )
        items.append((hits, dict.fromkeys(keys, i), answers, stats))

    def part(rows):
        return a.summary(rows, keys)

    start, finish = edges(seed, k)
    report = part(items)
    report.update(
        kind=pattern,
        first=part(items[:start]),
        middle=part(items[start:finish]),
        last=part(items[finish:]),
        early=part(items[finish : finish + 4]),
    )
    return report


def trial(seed, k, pattern, params, weights, **options):
    return score(
        seed, k, pattern, *collect(seed, k, pattern, params, weights, **options)
    )


def batch(seed, idx, forward=net, external=outside):
    params, data = teach(seed)
    init = start(seed)
    weights = [fit(data, init, flag, forward) for flag in (True, False)]
    return [
        trial(
            seed,
            k,
            KINDS[(idx + k) % 4],
            params,
            weights,
            forward=forward,
            external=external,
        )
        for k in range(8)
    ]


def study(seeds):
    return {
        "version": a.version(),
        "torch": str(torch.__version__),
        "batches": [batch(s, idx) for idx, s in enumerate(seeds)],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
