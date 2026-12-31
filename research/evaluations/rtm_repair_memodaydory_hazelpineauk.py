"""Test sign and confidence on unseen wiring after freezing the direct prior."""

import functools
import json
import operator

import numpy as np
import torch
from rtm_repair_memodaydory_olivecliffjay import (
    FAMILIES,
    GROUP,
    MASS,
    SIDES,
    State,
    a,
    classify,
    damage,
    duplicate,
    evaluate,
    initial,
    m,
    make_bank,
    moments,
    prepare,
    q,
    recover,
    release,
    schedule,
    score,
    snapshot,
    transfer,
    transition,
    variant,
    votes,
    x,
)
from rtm_repair_memodaydory_silvercedarauk import Adjust, d, fit, matched

SEEDS = range(322101001, 322101009)


def forward(data, core, w, mode, ratio, trace=None, losses=None):
    p, e, _, obs, masks, tabs, _, _, _ = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    scale, lag, fade = torch.as_tensor(core[:3]).sigmoid() * p.new_tensor(
        [0.8, 0.8, 0.5]
    )
    result = []
    h = p.new_zeros((len(p), 9, 4))
    for t in range(20):
        mass = state * obs[:, t, None]
        z = mass.sum((1, 2, 3, 4))
        post = mass / z[:, None, None, None, None]
        c = post.sum(-1)
        now = c.sum((2, 3))
        prev = state.sum((2, 3, 4))
        avg = post[..., 1].sum(1) / c.sum(1).clamp_min(1e-100)
        delta = post[..., 1] / c.clamp_min(1e-100) - avg[:, None]
        signs = (c * delta * (2 * avg[:, None] - 1)).sum((2, 3)) / now.clamp_min(1e-100)
        power = (c * delta.square()).sum((2, 3)) / now.clamp_min(1e-100)
        v = post[:, :, 0] + torch.where(
            masks[:, t, None, :, None], post[:, :, 1].flip(-1), post[:, :, 1]
        )
        mass_answer = v.flatten(2) @ tabs[:, t]
        cond = mass_answer / now.clamp_min(1e-100)[..., None]
        base = mass_answer.sum(1, keepdim=True)
        features = torch.cat(
            [
                torch.stack(
                    [
                        torch.ones_like(now),
                        (2 * z[:, None] - 1).expand_as(now),
                        now,
                        now - prev,
                    ],
                    2,
                ),
                base.expand_as(cond),
            ],
            2,
        )
        relation = torch.cat([signs[..., None], power[..., None], cond - base], 2)
        relation = relation / (0.0001 + relation.square()).sqrt()
        raw = features @ w[:32].view(8, 4) + h @ w[32:48].view(4, 4)
        view = (raw + (1 + h) * (relation @ w[48:72].view(6, 4))).tanh()
        tilt = (view @ w[72:76]).exp()
        if losses is not None:
            losses.append(-z.log().mean())
        factor = tilt / (tilt * now).sum(1, keepdim=True)
        ans = ((now * factor)[:, :, None] * cond).sum(1)
        result.append(ans)
        if mode == "stateless":
            h = torch.zeros_like(view)
        else:
            h = raw.tanh() if mode == "late" else view
        info = torch.stack(
            (
                torch.ones_like(z),
                2 * z - 1,
                now.square().sum(1),
                (now - prev).abs().sum(1),
            ),
            1,
        )
        forget = (fade * (info @ p.new_tensor(core[3:])).sigmoid())[
            :, None, None, None, None
        ]
        alpha = (info @ w[76:]).sigmoid()[:, None]
        fraction = {0.0: 0.0, 0.5: 0.5, 1.0: alpha, -1.0: 1 - alpha}[ratio]
        carried = post * (1 + fraction * (factor - 1))[:, :, None, None, None]
        u = (1 - forget) * carried + forget * carried.sum(1, keepdim=True) * prior
        v = 0.9 * u + 0.05 * (u[:, :, :, GROUP[1]] + u[:, :, :, GROUP[2]])
        history = e[:, t + 2 : t + 5, 40].flip(-1)
        r = scale * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        l = lag * torch.cat([history, -history], 1)
        rho = (
            0.16
            + torch.cat([r.expand(len(p), 3, 2), l[..., None].expand(-1, -1, 2)], 1)[
                ..., None, None
            ]
        )
        state = ((1 + rho) * v + (1 - rho) * v.flip(-1)) * 0.5
        if trace is not None:
            trace.append((state[0].numpy(), h[0].numpy(), ans[0].numpy()))
    return torch.stack(result, 1)


GAINS = {"plus": 1.0, "pos": 0.5, "zero": 0.0, "neg": -0.5, "minus": -1.0}


def signed(w, g):
    v = w.copy()
    v[48:72] *= g
    return v


def measures(data, core, w, fn=forward, mode="memory", ratio=1.0):
    losses = []
    z = fn(data, core, torch.from_numpy(w), mode, ratio, losses=losses)
    return [
        int((z.argmax(-1) == data[-1].argmax(-1)).sum()),
        float((z - data[-1]).square().sum(-1).mean()),
        float(torch.stack(losses).mean()),
    ]


def best(grid):
    return min(grid, key=lambda k: (grid[k][1], abs(GAINS[k]), -GAINS[k]))


def calibrate(models, curves, data, dev):
    alts = {}
    zero = np.zeros(80)
    for key, g in GAINS.items():
        models[key] = signed(models["memory"], g)
        alts[key] = models["adjust"].copy()
        alts[key][2] += g
    sweep = {
        tag: {key: measures(batch, models["adjust"], models[key]) for key in GAINS}
        for tag, batch in (("train", data), ("dev", dev))
    }
    sweep["direct"] = {key: measures(dev, core, zero) for key, core in alts.items()}
    curves["sweep"] = sweep
    curves["chosen"] = best(sweep["dev"])
    models["selected"] = models[curves["chosen"]]
    curves["calibration"] = best(sweep["direct"])
    models["calibrated"] = alts[curves["calibration"]]


def train(first, coef, n=8):
    data = matched(first, coef, n)
    models, curves = fit(data)
    calibrate(models, curves, data, matched(first + 10000, coef, n))
    return models, curves


def routes():
    return {
        "memory": ("selected", "memory", 1.0),
        **{tag: (tag, *cfg) for tag, cfg in FAMILIES.items() if tag != "memory"},
        **{k: (k, "memory", 1.0) for k in GAINS},
        "disable": ("selected", "late", 1.0),
        "nofeed": ("selected", "memory", 0.0),
        "neither": ("selected", "late", 0.0),
        "half": ("selected", "memory", 0.5),
        "contrary": ("selected", "memory", -1.0),
    }


def pending(p, ar, entries):
    v = np.zeros((1, 24, 41))
    v[0, :, 40] = [2 * int(row[2]) - 1 for row in ar] + [
        2 * int(e[0][6]) - 1 for e in entries
    ]
    obs, masks, tabs = zip(
        *[(d.like(row, mask), mask, pack[2]) for row, mask, pack, *_ in entries],
        strict=True,
    )
    tensor = lambda t: torch.from_numpy(np.stack(t)[None])
    data = (
        torch.from_numpy(p[None]),
        torch.from_numpy(v),
        None,
        tensor(obs),
        tensor(masks).bool(),
        tensor(tabs),
        None,
        None,
        None,
    )

    return (
        data,
        np.stack([np.stack([e[3][tag] for e in entries]) for tag in entries[0][3]]),
        tuple(entries[0][3]),
    )


def verify(batches, models, paths, execute=forward):
    rows = functools.reduce(operator.iadd, batches, [])
    inputs, values, tags = zip(*(r.pop("_pending") for r in rows), strict=True)
    assert len(set(tags)) == 1
    data = [
        torch.cat(t) if t[0] is not None else None for t in zip(*inputs, strict=True)
    ]
    errors = {}
    for key in [*paths, "calibrated", "adjust"]:
        if key in paths:
            w, mode, ratio = paths[key]
            core = models["adjust"]
            weights = models[w]
        else:
            core = models[key]
            weights = np.zeros(80)
            mode, ratio = "memory", 1.0
        y = execute(data, core, torch.from_numpy(weights), mode, ratio).numpy()
        ref = np.stack([v[tags[0].index(key)] for v in values])
        errors[key] = float(abs(y - ref).max())
        assert errors[key] < 1e-10 and all(
            q.rank(a) == q.rank(b)
            for a, b in zip(y.reshape(-1, 4), ref.reshape(-1, 4), strict=True)
        )
    return errors


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    assign=schedule,
    paths_fn=routes,
    cls=State,
    execute=forward,
):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    paths = paths_fn()
    bank = make_bank(p, ar, models, paths, cls)
    bank["calibrated"] = Adjust(p, ar, models["calibrated"], "adjust")
    fixed = moments(p)
    ref = bank["memory"]
    entries = []
    prob = []
    fractions = []
    alternative = 0.0
    error = nll = 0.0
    for t, event in enumerate(events):
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        y = pred["memory"]
        fractions.append(float(ref.ratio))
        alternative -= float(np.log(bank["half"].evidence))
        if t == 0:
            assert np.array_equal(y, pred["disable"]) and np.array_equal(
                y, pred["nofeed"]
            )
        prob.append(ref.belief)
        nll -= float(np.log(ref.evidence))
        entries.append((row, mask, pack, pred, snapshot(ref, y, ref.h)))
    error = max(error, duplicate(p, ar, entries, models, paths, execute))
    out, rows = score([(logs, entries)], {key: (0, key) for key in entries[0][3]})

    out["later"] = q.a.summary(rows[1:], tuple(entries[0][3]))
    out["posthalf"] = q.a.summary(rows[10:], tuple(entries[0][3]))
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = recover(clean, coef, models, True, entries, paths, cls)
    assert before == recover(
        ar, coef, models, False, entries, paths, cls
    ) and good == recover(clean, coef, models, True, entries, paths, cls)
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        mixed=evaluate(prob, labels),
        after_first=evaluate(prob[1:], labels[1:]),
        first_id=evaluate(prob[:1], labels[:1]),
        cause=int(labels[0]),
        nll=nll,
        alternative=alternative,
        fractions=fractions,
    )
    out["_pending"] = pending(p, ar, entries)
    return out


def study(seeds, train=train, run=run, paths_fn=routes, cls=State, execute=forward):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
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
                paths_fn=paths_fn,
                cls=cls,
                execute=execute,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    curves["errors"] = verify(batches, models, paths_fn(), execute)
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
