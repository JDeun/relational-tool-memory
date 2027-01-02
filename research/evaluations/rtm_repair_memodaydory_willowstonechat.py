"""Learn how much transferred evidence to admit into a single predictive state."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_roseportowl import (
    Filter,
    a,
    classify,
    compress,
    d,
    damage,
    dense,
    expand,
    h,
    m,
    moments,
    predict,
    q,
    score,
    transfer,
    transition,
    variant,
    visible,
    x,
)
from rtm_repair_memodaydory_snowybrookjay import own

SEEDS = range(301501001, 301501009)
TAGS = ("memory", "full", "intercept")


def starts(archive, coef, certain=False):
    return np.stack(
        [Filter(archive, coef, t, certain, False).prior() for t in ("once", "discard")]
    )


def training(seed, i, k, flips, coef):
    events = h.release(
        seed, k, q.u.KINDS[(i + k) % 4], (i + k) % 8 >= 4, x.truth(seed, k), seed
    )
    archive, logs = transfer(events, k % 2, flips)
    init = starts(archive, coef)
    examples = []
    for event, idx in zip(
        events, a.stream(seed, 135, k).integers(3, size=20), strict=True
    ):
        pre = q.tools.prepare(event, x.law(k % 2), np.full((10, 2), 0.05))
        row, known = q.tools.observe(event, pre, int(idx))
        mask = q.bits(event)[idx]
        obs = d.like(row, mask)
        pack = q.v.packet(row, known, pre[2])
        examples.append((obs, mask, pack[2]))
        logs.append((row, {}))
    own.grade([logs])
    target = np.eye(4)[[row[4].index(row[1].checked) for row, _ in logs[4:]]]
    return init, *(np.stack(v) for v in zip(*examples, strict=True)), target


def forecast(start, l, masks, tabs, w, tag):
    left, right = start.unbind(1)
    tv = (left - right).abs().sum((1, 2, 3)) / 2
    orientation = (left[:, 0] - left[:, 1]).sum((1, 2)).abs()
    raw = w[0] + tv * 0 if tag == "intercept" else w[0] + tv * w[1] + orientation * w[2]
    p = raw.sigmoid()[:, None, None, None]
    init = p * left + (1 - p) * right
    return dense(init, l, masks, tabs, l.new_zeros(l.shape[:2]), tag, l.new_zeros(3))


@torch.enable_grad()
def learn(first, coef, n=8):
    rows = [
        training(first + i, i, k, damage(first + i, k, variant(first, k, i)), coef)
        for i in range(n)
        for k in range(8)
    ]
    *data, target = [torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True)]
    weights = {}
    curves = {}
    for tag in TAGS:
        w = torch.zeros(
            1 if tag == "intercept" else 3, dtype=torch.float64, requires_grad=True
        )
        opt = torch.optim.Adam([w], lr=0.03)
        history = []
        for _ in range(16):
            opt.zero_grad()
            pred, _ = forecast(*data, w, tag)
            loss = ((pred - target) ** 2).sum(-1).mean()
            history.append(loss.item())
            loss.backward()
            opt.step()
        weights[tag] = w.detach().numpy().copy()
        curves[tag] = history
    return weights, curves


def trust(init, weights):
    u, v = init
    f = np.array([1.0, abs(u - v).sum() / 2, abs(moments(u)[3].sum())])
    p = {t: float(1 / (1 + np.exp(-f[: len(w)] @ w))) for t, w in weights.items()}
    return dict(
        **p,
        fixed=1.0,
        compressed=1.0,
        reverse=1 - p["memory"],
        half=0.5,
        discard=0.0,
        same_full=p["memory"],
    )


def state(init, p, tag):
    return compress(
        moments(p * init[0] + (1 - p) * init[1]),
        40 if tag in ("full", "fixed", "same_full") else 31,
    )


def step(s, row, mask, pack):
    y, z, _, _ = transition(expand(s), row, mask, pack)
    return y, compress(z, s.size)


def replay(ar, coef, entries, weights, certain):
    z = starts(ar, coef, certain)
    p = trust(z, weights)["memory"]
    s = state(z, p, "memory")
    trace = []
    for row, mask, pack, _, _ in entries:
        y, s = step(s, row, mask, pack)
        trace.append((p, s.tobytes(), y.tobytes()))
    return trace


def run(seed, k, kind, interrupt, coef, flips, weights):
    paths = []
    names = (*TAGS, "fixed", "compressed")
    error = 0.0
    for tag in names:
        events = h.release(seed, k, kind, interrupt, x.truth(seed, k), seed)
        ar, logs = transfer(events, k % 2, flips)
        init = starts(ar, coef)
        p = trust(init, weights)
        s = state(init, p[tag], tag)
        entries = []
        if tag == "memory":
            archive = ar
            other = {
                t: state(init, p[t], t)
                for t in ("reverse", "half", "discard", "compressed", "same_full")
            }
            accepted = p[tag]
        for event in events:
            v = expand(s)
            pre = q.tools.prepare(event, x.law(k % 2), visible(v, False))
            masks = q.bits(event)
            idx = q.rank(predict(v, masks, pre).max(2).sum(1))
            row, known = q.tools.observe(event, pre, idx)
            mask = masks[idx]
            pack = q.v.packet(row, known, pre[2])
            y, s = step(s, row, mask, pack)
            pred = {"memory": y}
            if tag == "memory":
                pred["direct"] = y
                for key, prev in other.items():
                    pred["shared_" + key], other[key] = step(prev, row, mask, pack)
            entries.append((row, mask, pack, pred, (p[tag], s.tobytes(), y.tobytes())))
        if tag in TAGS:
            raw = [(d.like(v[0], v[1]), v[1], v[2][2]) for v in entries]
            args = [torch.from_numpy(np.stack(u)[None]) for u in zip(*raw, strict=True)]
            out, states = forecast(
                torch.from_numpy(init[None]), *args, torch.from_numpy(weights[tag]), tag
            )
            for entry, ans, z in zip(
                entries, out[0].numpy(), states[0].numpy(), strict=True
            ):
                prior = compress(moments(z), s.size)
                error = max(
                    error,
                    float(abs(ans - entry[3]["memory"]).max()),
                    float(abs(prior - np.frombuffer(entry[4][1])).max()),
                )
                assert error < 1e-10 and q.rank(ans) == q.rank(entry[3]["memory"])
                if tag == "memory":
                    entry[3]["direct"] = ans
        paths.append((logs, entries))
    main = paths[0][1]
    routes = {key: (0, key) for key in main[0][3]}
    routes.update({tag: (i, "memory") for i, tag in enumerate(names) if i})
    out, _ = score(paths, routes)
    clean = [(t, y ^ int(b), g) for (t, y, g), b in zip(archive, flips, strict=True)]
    before = [v[4] for v in main]
    good = replay(clean, coef, main, weights, True)
    assert before == replay(archive, coef, main, weights, False) and good == replay(
        clean, coef, main, weights, True
    )
    revised = sum(
        q.rank(np.frombuffer(u[-1])) != q.rank(np.frombuffer(v[-1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=revised,
        accepted=accepted,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    weights, history = learn(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                weights,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": history,
        "accept": {k: v.tolist() for k, v in weights.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
