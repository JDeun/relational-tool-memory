"""Causal transport without access to test change windows or final labels."""

import json
from dataclasses import dataclass

import numpy as np
import rtm_repair_memodaydory_oceanfieldjay as own
import torch
from rtm_repair_memodaydory_clearfenlark import (
    Endpoint,
    ReadOnly,
    clock,
    draw,
    g,
    query,
)
from rtm_repair_memodaydory_oceanfieldjay import a, b, c, d, f, lut, q, x

SEEDS = range(286101001, 286101009)


def edges(seed, k):
    return int(a.stream(seed, 110, k).choice([3, 4, 5, 11, 12, 13])), int(
        a.stream(seed, 111, k).choice([14, 20, 21, 22])
    )


def release(seed, k, pattern, interrupt, truth):
    block = 4
    turn, latest = edges(seed, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
    cut = int(a.stream(seed, 112, k).choice([3, 4, 5, 19, 20, 21, 22]))
    gap = int(a.stream(seed, 113, k).integers(3, 15))
    rng = a.stream(seed, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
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
        if truth:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut:
            orientation ^= 1
        assigned = orientation
        prob = 0.42 if n < lag else (0.20, 0.64)[assigned ^ signs[n - lag]]
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 7 else prob):
            mode ^= 1


# Channels hold the initial partition under four histories.
GROUP = np.stack([np.arange(10), c.FIRST, c.SECOND, np.arange(10)])
PROJ = torch.tensor(np.eye(10)[GROUP])
MATCH = GROUP == np.arange(10)
BASE = np.array([0.06, 0.09, 0.42])
LOGIT = np.log(BASE / (1 - BASE))


def initial():
    z = np.zeros((4, 2, 10, 2))
    z[0] = 0.025
    return z


def marginal(z):
    return sum(s[:, inv] for s, inv in zip(z, np.argsort(GROUP), strict=True))


def expand(ev):
    return np.stack([ev[:, idx] for idx in GROUP])


def update(s, obs, agree, weights):
    mass = s * obs
    norm = mass.sum((1, 2, 3, 4), keepdim=True)
    post = mass / norm

    def current(y):
        return torch.einsum("bcg,cgj->bj", y.sum((2, 4)), PROJ)

    w = current(post)
    feat = torch.stack(
        (
            torch.ones_like(agree),
            w.square().sum(1),
            (current(s) - w).abs().sum(1),
            agree,
        ),
        1,
    )
    rates = torch.sigmoid(s.new_tensor(LOGIT) + feat @ weights)
    u, v, p = [rates[:, i, None, None, None] for i in range(3)]
    orig, once, again, back = post.unbind(1)
    moved = torch.stack(
        (
            (1 - u) * orig,
            (1 - v) * once + u * orig,
            again + 0.5 * v * once,
            back + 0.5 * v * once,
        ),
        1,
    )
    nxt = (1 - p[:, None]) * moved + p[:, None] * moved.flip(-1)
    return nxt, norm.flatten(), rates


def transition(s, obs, agree, coef):
    out, _, rates = update(
        torch.from_numpy(s[None]),
        torch.from_numpy(obs[None]),
        torch.tensor([agree], dtype=torch.float64),
        coef,
    )
    return out.numpy()[0], rates.numpy()[0]


def direct(s, obs, rates):
    u, v, p = rates
    post = s * obs
    mat = np.array(
        [[1 - u, u, 0, 0], [0, 1 - v, v / 2, v / 2], [0, 0, 1, 0], [0, 0, 0, 1]]
    )
    return np.einsum(
        "chgm,cj,mt->jhgt", post / post.sum(), mat, [[1 - p, p], [p, 1 - p]]
    )


def external(s, obs, agree, coef):
    w = marginal(s * obs / (s * obs).sum()).sum((0, 2))
    feat = np.array([1.0, w @ w, abs(w - marginal(s).sum((0, 2))).sum(), agree])
    return direct(s, obs, 1 / (1 + np.exp(-LOGIT - feat @ coef.numpy())))


def training(seed, i, k):
    events = x.release(
        seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k)
    )
    law = x.law(k % 2)
    select = a.stream(seed, 114, k)
    trace, signs = [], []
    for event in events:
        pre = q.tools.prepare(event, law, np.full((10, 2), 0.05))
        act = int(select.integers(3))
        row, _ = q.tools.observe(event, pre, act)
        signs.append(row[6])
        trace.append((expand(d.like(row, q.bits(event)[act])), d.match(signs)))
    assert len(trace) == 24
    return trace


@torch.enable_grad()
def fit(seed, count=8):
    traces = [training(seed + i, i, k) for i in range(count) for k in range(8)]
    data = [
        tuple(torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True))
        for rows in zip(*traces, strict=True)
    ]
    out = []
    for dynamic in (False, True):
        coef = torch.zeros((4, 3), dtype=torch.float64, requires_grad=True)
        mask = torch.ones_like(coef)
        if not dynamic:
            mask[1:] = 0
        optimizer = torch.optim.Adam([coef], lr=0.04)
        for _ in range(48):
            optimizer.zero_grad()
            s = torch.from_numpy(initial()).expand(len(traces), -1, -1, -1, -1)
            losses = []
            for obs, sign in data:
                s, mass, _ = update(s, obs, sign, coef * mask)
                losses.append(-torch.log(mass).mean())
            torch.stack(losses).mean().backward()
            optimizer.step()
        out.append((coef * mask).detach())
    return out


@dataclass
class Frame:
    row: tuple
    pack: tuple
    mask: np.ndarray
    predictions: dict
    after: bytes
    same: float
    probs: np.ndarray
    rates: np.ndarray
    prior: np.ndarray


def evidence(s, mask, row):
    obs = expand(d.like(row, mask))
    post = s * obs
    return obs, post / post.sum()


def read(post, mask, pack):
    gm = marginal(post)
    return (gm[0] + q.swap(gm[1], mask)).ravel() @ pack[2]


def controls(frame, post, weights, model, bank):
    pack = frame.pack
    gm = marginal(post)
    belief = gm[0] + q.swap(gm[1], frame.mask)
    reset = x.decode(marginal(initial()), frame.mask, frame.row[3])
    opts = q.h.predict(belief, q.v.full(pack, weights), model)
    frame.predictions.update(
        reset=reset.ravel() @ pack[2],
        reader=q.predict(belief, pack, bank, model),
        erased=opts["erased"],
        opposite=opts["opposite"],
        output_fixed=opts["residual"],
    )


def live(events, flag, coef, tag, choose=None):
    s = initial()
    ref = initial()
    law = x.law(flag)
    signs, records = [], []
    for event in events:
        gm = marginal(s)
        pre = q.tools.prepare(event, law, gm.sum(0))
        masks = q.bits(event)
        p = x.forecast(gm, masks, pre[2], pre[4])
        i = x.select(p) if choose is None else choose(s, pre, masks, p, event[3], signs)
        if tag == "memory":
            alt = x.forecast(marginal(ref), masks, pre[2], pre[4])
            assert abs(alt - p).max() < 1e-10
            if choose is None:
                assert i == x.select(alt)
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        obs, post = evidence(s, mask, row)
        ans = read(post, mask, pack)
        preds = {tag: ans}
        signs.append(row[6])
        agree = d.match(signs)
        if tag == "permanent":
            rates = np.array([0.0, 0.0, 0.42])
            z = direct(s, obs, rates)
        else:
            z, rates = transition(s, obs, agree, coef)
        if tag == "memory":
            preds["direct"] = own.answer(alt, i, row[7][1])
            ref = external(ref, obs, agree, coef)
            assert abs(ref - z).max() < 1e-10
            assert (
                q.rank(ans) == q.rank(preds["direct"])
                and abs(ans - preds["direct"]).max() < 1e-10
            )
        records.append(
            Frame(
                row,
                pack,
                mask,
                preds,
                z.tobytes(),
                float(post.sum((1, 3))[MATCH].sum()),
                marginal(post).sum((0, 2)),
                rates,
                s,
            )
        )
        s = z
    return records


def replay(path, coef, omit):
    s = initial()
    signs, states = [], []
    for i, v in enumerate(path, 1):
        obs, post = evidence(s, v.mask, v.row)
        ans = read(post, v.mask, v.pack)
        signs.append(v.row[6])
        s, _ = transition(
            s, np.ones_like(obs) if omit == i else obs, d.match(signs), coef
        )
        states.append((s.tobytes(), ans))
    return states


def validate(path, coef, pivot):
    ref = [(v.after, v.predictions["memory"]) for v in path]
    bad = replay(path, coef, pivot)
    for omit in (None, pivot, None):
        for (s, p), (state, ans) in zip(
            replay(path, coef, omit), ref if omit is None else bad, strict=True
        ):
            assert s == state and p.tobytes() == ans.tobytes()
    return [q.rank(y) != q.rank(p) for (_, y), (_, p) in zip(ref, bad, strict=True)]


def truth_after(seed, k, kind):
    left, right = edges(seed, k)
    links = a.stream(seed, 107, k).permutation(6)
    mask = np.zeros(6, int)
    mask[links[3:]] = 1
    idx = np.flatnonzero((q.d.e.u.LINK == (mask[:, None] == mask)).all((1, 2))).item()
    return [
        int(
            GROUP[
                0
                if n < left or kind == "stable"
                else 1
                if n < right or kind == "switch"
                else 2
                if kind == "again"
                else 3,
                idx,
            ]
        )
        for n in range(24)
    ]


def score(seed, k, kind, interrupt, paths, damage):
    logs = [[(v.row, v.predictions) for v in path] for path in paths.values()]
    routes = {key: (i, key) for i, path in enumerate(logs) for key in path[0][1]}
    assert len(routes) == sum(len(path[0][1]) for path in logs)
    own.grade(logs)
    items = [
        q.v.c.record(frames, routes, damage[n], n)
        for n, frames in enumerate(zip(*logs, strict=True))
    ]

    def part(rows):
        return q.a.summary(rows, tuple(routes))

    left, right = edges(seed, k)
    truth = truth_after(seed, k, kind)
    result = part(items)
    result.update(
        kind=kind,
        interrupt=interrupt,
        damaged_answers=sum(damage),
        first=part(items[:left]),
        middle=part(items[left:right]),
        last=part(items[right:]),
        early=part(items[right : right + 4]),
        same=[int(v == truth[0]) for v in truth],
        trust={
            key: [
                [v.same, float(v.probs[t]), int(q.rank(v.probs) == t)]
                for v, t in zip(path, truth, strict=True)
            ]
            for key, path in paths.items()
        },
    )
    return result


def run(seed, k, kind, interrupt, weights, model, bank, models):
    def stream():
        return release(seed, k, kind, interrupt, x.truth(seed, k))

    rules = {
        "memory": models[1],
        "constant": models[0],
        "fixed": torch.zeros_like(models[0]),
        "permanent": None,
    }
    paths = {tag: live(stream(), k % 2, coef, tag) for tag, coef in rules.items()}
    for v in paths["memory"]:
        controls(v, evidence(v.prior, v.mask, v.row)[1], weights, model, bank)
    damage = validate(paths["memory"], models[1], q.v.c.pivot(seed, k))
    return score(seed, k, kind, interrupt, paths, damage)


def batch(seed, idx, weights, model, bank, models):
    return [
        run(
            seed,
            k,
            q.u.KINDS[(idx + k) % 4],
            (idx + k) % 8 >= 4,
            weights,
            model,
            bank,
            models,
        )
        for k in range(8)
    ]


def study(seeds):
    weights, _ = f.develop(seeds[0] + 30000, 4)
    before = f.snapshot(weights)
    model = b.reader(seeds[0] + 40000, weights)
    bank = lut.catalog(weights)
    models = fit(seeds[0] + 50000)
    reports = [batch(s, i, weights, model, bank, models) for i, s in enumerate(seeds)]
    assert before == f.snapshot(weights)
    return {
        "version": a.version(),
        "batches": reports,
        "fit": [coef.tolist() for coef in models],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
