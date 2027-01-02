"""Paired positive and null controls for transition dependence on the latent interpretation."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_maplearchswift import (
    Link,
    a,
    classify,
    d,
    damage,
    expand,
    initial,
    m,
    moments,
    prepare,
    q,
    read,
    replay,
    score,
    train_loss,
    transfer,
    transport,
    variant,
    votes,
    x,
)
from rtm_repair_memodaydory_silverfirchat import (
    Endpoint,
    ReadOnly,
    clock,
    draw,
    edges,
    g,
    query,
)
from rtm_repair_memodaydory_snowybrookjay import Filter, answers, features, own, prefix

SEEDS = range(304501001, 304501009)


def rate(truth, effect):
    return 0.42 + 0.32 * effect * (1 - 2 * int(truth))


def release(seed, k, pattern, interrupt, truth, shared, effect):
    block = 4
    turn, latest = edges(shared, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
    cut = int(a.stream(shared, 126, k).integers(2, 24))
    gap = int(a.stream(shared, 127, k).integers(4, 13))
    rng = a.stream(shared, 71 + 2 * block, k)
    _lag, orientation = int(rng.integers(3)), int(rng.integers(2))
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
        prob = rate(truth, effect)
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 9 else prob):
            mode ^= 1


def training(seed, i, k, flips, coef, effect):
    events = release(
        seed,
        k,
        q.u.KINDS[(i + k) % 4],
        (i + k) % 8 >= 4,
        x.truth(seed, k),
        seed,
        effect,
    )
    archive, logs = transfer(events, k % 2, flips)
    inputs = prefix(archive)
    bank = [Filter(archive, coef, j, verify=False) for j in ("once", "discard")]
    start = bank[0].prior()
    examples = []
    for event, idx in zip(
        events, a.stream(seed, 135, k).integers(3, size=20), strict=True
    ):
        pre = q.tools.prepare(event, x.law(k % 2), np.full((10, 2), 0.05))
        row, known = q.tools.observe(event, pre, int(idx))
        mask = np.asarray(q.bits(event)[idx], dtype=bool)
        obs = d.like(row, mask)
        pack = q.v.packet(row, known, pre[2])
        inputs.append(features(obs, row[6], False))
        z = np.array([(b.prior() * obs).sum() for b in bank])
        post = np.stack([b.advance([obs], row[6]) for b in bank])
        ans = np.stack([read(p, mask, pack) for p in post])
        tab = np.asarray(pack[2])
        ref = answers(
            torch.from_numpy(post), torch.from_numpy(mask), torch.from_numpy(tab)
        ).numpy()
        assert np.max(abs(ref - ans)) < 1e-10
        examples.append((obs, mask, tab, z, ans))
        logs.append((row, {"memory": ans[0]}))
    own.grade([logs])
    target = np.eye(4)[[row[4].index(row[1].checked) for row, _ in logs[4:]]]
    return (
        start,
        *(np.stack(z) for z in zip(*inputs, strict=True)),
        *(np.stack(z) for z in zip(*examples, strict=True)),
        target,
    )


def samples(first, coef, n, effect):
    rows = [
        training(
            first + i, i, k, damage(first + i, k, variant(first, k, i)), coef, effect
        )
        for i in range(n)
        for k in range(8)
    ]
    return [torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True)]


@torch.enable_grad()
def train(first, coef, n=8, effect=1):
    data = samples(first, coef, n, effect)
    models = {}
    curves = {}
    for key, count in (("memory", 2), ("constant", 1)):
        mask = (torch.arange(2) < count).double()
        z = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([z], lr=0.03)
        curves[key] = []
        for _ in range(8):
            optimizer.zero_grad()
            loss = train_loss(data, z * mask)
            curves[key].append(loss.item())
            loss.backward()
            optimizer.step()
        models[key] = (z * mask).detach().numpy()
    return models, curves


def run(seed, k, kind, interrupt, coef, flips, models, effect=1):
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, effect)
    ar, logs = transfer(events, k % 2, flips)
    ref = initial(ar, coef)
    bank = {
        j: Link(ref, models.get(j, models["memory"]), j)
        for j in (
            "memory",
            "constant",
            "swap",
            "diag",
            "readout",
            "one_swap",
            "one_diag",
        )
    }
    bank["fixed"] = Link(ref, np.zeros(2), "fixed")
    for key in ("diag", "one_diag"):
        bank[key].mat *= np.eye(2)
    bank["one_swap"].mat = bank["swap"].mat.copy()
    entries = []
    error = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        probs, _ = votes(expand(bank["fixed"].state), masks, pre)
        i = q.rank(probs.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        for j in ("one_swap", "one_diag"):
            b = bank[j]
            b.tag = "readout"
        pred = {j: b.see(row, mask, pack) for j, b in bank.items()}
        raw = ref * d.like(row, mask)
        post = raw / raw.sum()
        direct = read(post, mask, pack)
        ref = transport(
            torch.from_numpy(post), torch.from_numpy(models["memory"])
        ).numpy()
        b = bank["memory"]
        y = pred["memory"]
        error = max(
            error,
            float(abs(direct - y).max()),
            float(abs(expand(b.state) - moments(ref)).max()),
        )
        assert q.rank(y) == q.rank(direct) and error < 1e-10
        for key in ("readout", "one_swap", "one_diag"):
            assert np.max(abs(bank[key].state - bank["fixed"].state)) < 1e-10
        pred["direct"] = direct
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _ = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[2])) != q.rank(np.frombuffer(v[2]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        effect=effect,
    )
    return out


def scenario(first, fit, effect):
    models, curves = train(first + 60000, fit[1], effect=effect)
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
                effect,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    pos = scenario(first, fit, 1)
    pos["controls"] = [scenario(first, fit, z) for z in (-1, 0)]
    return pos


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
