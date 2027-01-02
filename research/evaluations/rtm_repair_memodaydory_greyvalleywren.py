"""Choose a different basic request without changing the transition sign."""

import json
from itertools import product

import numpy as np
import torch
from rtm_repair_memodaydory_oakhillsiskin import visible
from rtm_repair_memodaydory_pinefieldmyna import (
    EPS,
    External,
    a,
    agree,
    b,
    e,
    estimate,
    external_replay,
    joint,
    prior,
    question,
    rank,
    scores,
    single,
    targets,
)

SEEDS = range(350301001, 350301009)
ARMS = ("trust", "expected", "off", "wide", "direct", "hit", "same")
READ = {
    "trust": "memory",
    "expected": "memory",
    "off": "off",
    "wide": "wide",
    "direct": "adjust",
    "hit": "adjust",
    "same": "memory",
}


def pair(bits):
    return (tuple(bits[:2]).index(bits[2]), 2)


def observation(part, pool):
    mass = part.sum(-1)
    answer = np.divide(
        part @ pool[:4, :4],
        mass[..., None],
        out=np.full_like(part, 0.25),
        where=mass[..., None] > 0,
    )
    return mass, answer.reshape(20, 4)


def alternatives(pre, masks, choices):
    return [
        (
            masks[i],
            observation(pre[2][:, i].sum(1), pre[4]),
            [observation(pre[2][:, i, y], pre[4]) for y in (0, 1)],
        )
        for i in choices
    ]


def compare(snapshot, options):
    records = []
    base = None
    for mask, regular, menu in options:
        j = joint(snapshot, mask, menu)
        assert abs(j.sum((1, 2)) - 1).max() < 1.0e-10
        raw, p, _ = scores(j, snapshot[1])
        if base is None:
            base = p
        assert abs(base - p).max() < 1e-10
        table = estimate(snapshot, mask, regular, [menu])
        item = table["menus"][0]
        assert (
            abs(np.array([table["worst"][0], item[7], item[1]]) - raw).max() < 1.0e-10
        )
        records.append(raw)
    return np.stack(records)


def decide(key, matrix):
    if key == "same":
        return 1
    if key == "hit":
        return int(np.flatnonzero(matrix[:, 2] >= max(matrix[:, 2]) - EPS)[0])
    column = 1 if key in ("expected", "direct") else 0
    return question(matrix[:, [column, 1 - column, 2]], True)


class One:
    arms = ARMS
    times = (2,)
    read = READ

    def action(self, key, matrix, t):
        return decide(key, matrix)


def route(seed, k, kind, interrupted, flips, coef, models, fits, key, design):
    events = a.release(
        seed, k, kind, interrupted, a.x.truth(seed, k), seed, a.schedule(seed, k)
    )
    ar, logs = a.transfer(events, k % 2, flips)
    p = a.initial(ar, coef)
    tag = design.read[key]
    parts = (
        prior.split([ar], coef)
        if tag != "adjust"
        else single(torch.from_numpy(p[None]))
    )
    gamma = (
        fits["flat"][0] if tag == "memory" else fits["full"][0] if tag == "wide" else 0
    )
    engine = External(parts, ar, models["adjust"], gamma, tag in ("memory", "off"))
    stream = []
    decisions = {}
    estimates = []
    inputs = []
    steps = []
    for t, event in enumerate(events):
        _board, _scout, service, bits, _ = event
        pre = a.prepare(event, a.x.law(k % 2))
        masks = a.q.bits(event)
        assert len(service.calls["same"]) == 1
        allowed = pair(bits)
        idx = 2
        if t in design.times:
            opts = alternatives(pre, masks, allowed)
            snap = engine.snapshot()
            matrix = compare(snap, opts)
            which = design.action(key, matrix, t)
            idx = allowed[which]
            decisions[t] = {
                "scores": matrix.tolist(),
                "choices": list(map(int, allowed)),
                "position": which,
            }
            inputs.append((t, snap, opts))
        assert bits[idx] == bits[2] and len(service.calls["same"]) == 1
        row, known = a.q.tools.observe(event, pre, idx)
        ev, _, tab = pack = a.q.v.packet(row, known, pre[2])
        mask = masks[idx]
        assert not service.verify.used and len(service.calls["same"]) == 2
        bit = row[7][1]
        if t in design.times:
            ev2, tab2 = opts[which][2][bit]
            assert abs(ev - ev2).max() < 1e-10 and abs(tab - tab2).max() < 1e-10
        stream.append((row, mask, pack))
        estimates.append(engine.update(ev, mask, tab, bits[idx]))
        steps.append([int(idx), int(bits[idx]), int(pre[1]), int(bit)])
    assert len(steps) == 20
    data = visible(p, ar, stream)
    return (
        (*data[:7], data[3], None),
        (logs, stream),
        ar,
        {"steps": steps, "decisions": decisions},
        estimates,
        inputs,
    )


def acquire(first, coef, models, fits, n, design):
    groups = {k: [] for k in design.arms}
    sealed = {k: [] for k in groups}
    ctx = []
    traces = {k: [] for k in groups}
    for i, k in product(range(n), range(8)):
        seed = first + i
        flips = a.model.damage(seed, k, a.model.variant(first, k, i))
        audit = {}
        for key, batch in groups.items():
            data, held, ar, details, out, snaps = route(
                seed,
                k,
                a.q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                flips,
                coef,
                models,
                fits,
                key,
                design,
            )
            batch.append(data)
            sealed[key].append(held)
            audit[key] = details
            traces[key].append((out, snaps))
            if key == "trust":
                archive = ar
            else:
                assert torch.equal(data[0], groups["trust"][-1][0])
                for x, y in zip(details["steps"], audit["trust"]["steps"], strict=True):
                    assert x[1:3] == y[1:3]
                    if x[0] == y[0]:
                        assert x == y
        ctx.append((audit, tuple(map(bool, flips)), archive))
    sets = {
        key: [None if x[0] is None else torch.cat(x) for x in zip(*rows, strict=True)]
        for key, rows in groups.items()
    }
    return sets, sealed, ctx, traces


def trajectory(data, core, kind, parts, gamma, store):
    yes, no, start = parts
    inputs = [
        torch.cat([yes, no]),
        *(None if x is None else torch.cat([x, x]) for x in data[1:]),
    ]
    logit = start
    levels = []

    def op(f, score, alpha, effect, state, obs, **kwargs):
        nonlocal logit
        left, right = state.chunk(2)
        store.append((torch.stack([left, right], 1).numpy(), logit.sigmoid().numpy()))
        u, v = (state * obs[:, None]).sum((1, 2, 3, 4)).log().chunk(2)
        logit = logit + (u - v)
        levels.append(logit.sigmoid())
        c = logit.sigmoid() - start.sigmoid()
        return b.modify(f, torch.cat((c, -c))[:, None, None], alpha)

    y = b.forward(inputs, core, kind, gamma, op=op)
    w = torch.stack(levels, 1)
    return e.mix(y, w), w


def cross(groups, models, parts, fits, ctx, design, traces):
    errors = []
    values = {}
    trusts = {}
    core = models["adjust"]
    for key, data in groups.items():
        v = {}
        q = {}
        for tag, kind, gamma in (
            ("memory", "flat", fits["flat"][0]),
            ("off", "flat", 0),
            ("wide", "full", fits["full"][0]),
            ("adjust", "full", 0),
        ):
            snapshots = []
            pair = single(data[0]) if tag == "adjust" else parts
            y, w = trajectory(data, core, kind, pair, gamma, snapshots)
            if tag == "adjust":
                direct = b.forward(data, core, "full", 0)
                errors.append(agree(y, direct))
                y = direct
            v[tag] = y
            q[tag] = w
            if tag != design.read[key]:
                continue
            for i, (out, seen) in enumerate(traces[key]):
                truth = ctx[i][0][key]["decisions"]
                errors.extend(
                    [
                        agree(y[i], torch.from_numpy(np.stack([a0 for a0, _ in out]))),
                        abs(w[i].numpy() - np.array([w0 for _, w0 in out]))
                        .max()
                        .item(),
                    ]
                )
                for t, (x, weight), opts in seen:
                    z, r = snapshots[t]
                    errors.extend([abs(x - z[i]).max().item(), abs(weight - r[i])])
                    mat = np.stack(
                        [
                            scores(joint((z[i], r[i]), m, menu), r[i])[0]
                            for m, _, menu in opts
                        ]
                    )
                    errors.append(abs(mat - truth[t]["scores"]).max().item())
                    assert design.action(key, mat, t) == truth[t]["position"]
        v["calculator"] = a.r.forward(
            data, core, torch.from_numpy(models["calculator"]), "stateless", 1.0
        )
        for f in v.values():
            rank(f)
        values[key] = v
        trusts[key] = q
    assert max(errors) < 1e-10
    return values, trusts, errors


def study(seeds, design=None):
    if design is None:
        design = One()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = e.train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    datasets, sealed, ctx, traces = acquire(first, coef, models, fits, n, design)
    data = datasets["trust"]

    def replay(corrected):
        archives = []
        for _, flips, ar in ctx:
            if corrected:
                ar = [
                    (q, y ^ int(bit), c)
                    for (q, y, c), bit in zip(ar, flips, strict=True)
                ]
            archives.append(ar)
        priors = prior.split(archives, coef)
        result = e.simulate(data, core, "flat", priors, gamma)
        certain = b.forward([priors[0], *data[1:]], core, "flat", 0)
        return priors, result, certain, b.fingerprint([*result[:4], certain])

    old = replay(False)
    new = replay(True)
    for tag, reference in ((False, old), (True, new)):
        repeated = replay(tag)
        assert reference[-1] == repeated[-1] and reference[1][-1] == repeated[1][-1]
        assert torch.equal(reference[1][0], repeated[1][0])
    parts = old[0]
    y, w, components, logratio, _ = old[1]
    off, w0, comp0, _, _ = e.simulate(data, core, "flat", parts, 0)
    y2, w2, comp2 = e.dense(data, core, parts, gamma)
    pp = prior.branches(data, core, "flat", parts)
    ref, rw = prior.predict(pp, 1)
    errors = [
        agree(y, y2),
        agree(components, comp2),
        (w - w2).abs().max().item(),
        agree(y[:, :1], off[:, :1]),
        agree(off, ref),
        agree(comp0, torch.cat(pp[:2])),
        (rw - w0).abs().max().item(),
    ]
    pred = {
        "memory": y,
        "feedback_off": off,
        "trust_only": old[2],
        "repair_only": new[1][0],
        "fixed": new[2],
        "transition_only": e.mix(components, w0),
        "read_only": e.mix(comp0, w),
    }
    for key, g in (("negative", -gamma), ("plus", 4), ("minus", -4)):
        pred[key] = e.simulate(data, core, "flat", parts, g)[0]
    for kind in b.KINDS:
        pred[kind + "_off"] = b.forward(data, core, kind, 0)
        if kind == "flat":
            continue
        pred[kind + "_same"] = e.simulate(data, core, kind, parts, gamma)[0]
        pred[kind + "_fit"] = e.simulate(data, core, kind, parts, fits[kind][0])[0]
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    for tag in ("adjust", "calibrated"):
        pred[tag] = a.r.forward(
            data, models[tag], torch.zeros(80, dtype=y.dtype), "memory", 1.0
        )
    errors.append(agree(pred["full_off"], pred["adjust"]))
    assert max(errors) < 1.0e-10
    for val in pred.values():
        rank(val)
    values, trusts, checks = cross(datasets, models, parts, fits, ctx, design, traces)
    for key, name in (
        ("memory", "memory"),
        ("off", "feedback_off"),
        ("wide", "full_fit"),
        ("calculator", "legacy_calculator"),
        ("adjust", "adjust"),
    ):
        checks.append(agree(values["trust"][key], pred[name]))
    assert max(checks) < 1e-10
    errors.append(max(checks))
    for key in ("trust", "expected"):
        errors.extend(
            external_replay(
                datasets[key],
                core,
                parts,
                [ar for _, _, ar in ctx],
                gamma,
                values[key]["memory"],
                trusts[key]["memory"],
            )
        )
    truth = {k: targets(v, values[k]["memory"]) for k, v in sealed.items()}
    gold = truth["trust"]
    assert all(torch.equal(gold, v) for v in truth.values())
    return {
        "times": list(design.times),
        "read": design.read,
        "training": fits,
        "checks": count,
        "errors": errors,
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "gold": gold.tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "trust": w.tolist(),
        "evidence": logratio.tolist(),
        "restored": [old[-1], new[-1], old[1][-1], new[1][-1]],
        "audits": [info for info, _, _ in ctx],
        "crossed": {
            k: {n: p.tolist() for n, p in v.items()} for k, v in values.items()
        },
        "trust_grid": {
            k: {n: p.tolist() for n, p in v.items()} for k, v in trusts.items()
        },
        "histories": [[design.times[0], any(flips)] for info, flips, _ in ctx],
        "damage": [sum(flips) for _, flips, _ in ctx],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
