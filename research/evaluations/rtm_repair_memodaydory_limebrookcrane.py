"""Save a single check for the next timestep if current evidence is weak."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_oakhillsiskin as initial
import torch
from rtm_repair_memodaydory_copperbluffkite import Covariance, budget
from rtm_repair_memodaydory_oakhillsiskin import (
    a,
    agree,
    b,
    decide,
    e,
    linear,
    past,
    prior,
    rank,
    targets,
    visible,
)

SEEDS = range(348501001, 348501009)


class Deferred(Covariance):
    fraction = 0.5
    extra = (*Covariance.extra, "once", "early")

    def calibrate(self, train, weights):
        gate = super().calibrate(train, weights)
        scores = [
            max(self.predict(info["tables"], info["t"], weights)["trust"])
            for _, info in train
        ]
        gate["early"] = budget(scores, 0.75)
        return gate

    def choices(self, tables, t, old, learned):
        actions = super().choices(tables, t, old, learned)
        table = tables["trust"]
        scores = linear(self.features(table, t, 0), learned["weights"]["trust"])
        actions["once"] = actions["trust"]
        actions["early"] = decide(table, scores, learned["gate"]["early"][0])
        return actions

    def eligible(self):
        return (*self.rules, "fixed")


def ask(service, cells, menus, record, actions, replies):
    row, mask, pack = record
    assert not service.verify.used
    bits = {}
    for tag, j in actions.items():
        assert j in (-1, 0, 1, 2) and tag not in replies
        if j < 0:
            continue
        bit = service.verify.ask(tag, cells[j])
        assert bit == bits.setdefault(j, bit)
        ev, tab = menus[j][bit]
        replies[tag] = ((*row[:3], ev, *row[4:]), mask, (ev, pack[1], tab))
    assert service.verify.used == {k for k, v in actions.items() if v >= 0}
    return bits


def observe(seed, k, kind, interrupt, coef, flips, models, fits, selector, eligible):
    pattern = a.schedule(seed, k)
    events = a.release(seed, k, kind, interrupt, a.x.truth(seed, k), seed, pattern)
    ar, logs = a.transfer(events, k % 2, flips)
    p = a.initial(ar, coef)
    fixed = a.moments(p)
    bank = a.model.make_bank(p, ar, models, a.PATHS, a.r.State)
    stream = []
    replies = {}
    info = None
    waiting = ()
    for t, event in enumerate(events):
        board, scout, service, _, masked = event
        pre = a.prepare(event, a.x.law(k % 2))
        masks = a.q.bits(event)
        table, _ = a.votes(fixed, masks, pre)
        i = a.q.rank(table.max(2).sum(1))
        row, known = a.q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = a.q.v.packet(row, known, pre[2])
        record = row, mask, pack
        _, fixed, _, mass = a.transition(fixed, *record)
        y = row[7][1]
        assert abs(mass - table[i, y].sum()) < 1e-10
        if (info is None and a.surprise(t, mass)) or waiting:
            cells, menus = a.panels(
                board, scout, masked, *pre[:2], i, y, pre[2][:, i, y], pre[4]
            )
            old = (
                a.decide(bank, mask, menus, models, a.choose)[0]["calculator"]
                if info is None
                else 0
            )
            # The second choice receives only the common prefix without any check.
            actions, tables = selector(
                p,
                ar,
                past(stream),
                coef,
                models,
                fits,
                mask,
                (row[3], pack[2]),
                menus,
                old,
                row[6],
            )
            assert set(actions) == set(selector.arms)
            if info is None:
                bits = ask(service, cells, menus, record, actions, replies)
                info = {
                    "t": t,
                    "tables": tables,
                    "initial": actions,
                    "actions": actions.copy(),
                    "bits": bits,
                    "first_calls": sorted(service.verify.used),
                    "second": None,
                }
                waiting = tuple(k for k in eligible if actions[k] < 0 and t < 19)
            else:
                assert t == info["t"] + 1
                actions = {k: actions[k] for k in waiting}
                bits = ask(service, cells, menus, record, actions, replies)
                info["second"] = {
                    "t": t,
                    "tables": tables,
                    "actions": actions,
                    "bits": bits,
                    "calls": sorted(service.verify.used),
                }
                info["actions"].update(actions)
                waiting = ()
        elif info is None:
            for tag in a.READERS:
                bank[tag].see(*record)
        stream.append(record)
    assert len(stream) == 20 and not waiting
    if info is not None:
        calls = info["first_calls"] + (
            info["second"]["calls"] if info["second"] else []
        )
        assert sorted(calls) == sorted(replies)
        info["calls"] = sorted(calls)
    return p, ar, logs, stream, info, replies


def window(info, key):
    return (
        info["second"] if info["second"] and key in info["second"]["actions"] else info
    )


def acquire(first, coef, models, fits, n, selector, eligible):
    arms = selector.arms + ("skip",)
    groups = {k: [] for k in arms}
    sealed = []
    context = []
    for i, k in product(range(n), range(8)):
        seed = first + i
        flips = a.model.damage(seed, k, a.model.variant(first, k, i))
        p, ar, logs, stream, info, replies = observe(
            seed,
            k,
            a.q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            coef,
            flips,
            models,
            fits,
            selector,
            eligible,
        )
        common = visible(p, ar, stream)
        for key in arms:
            seq = list(stream)
            if key in replies:
                seq[window(info, key)["t"]] = replies[key]
            data = visible(p, ar, seq) if key in replies else common
            groups[key].append((*data[:7], common[3], None))
            if key == "trust":
                sealed.append((logs, seq))
        context.append((info, tuple(map(bool, flips)), ar))
    data = {
        k: [torch.cat(x) if x[0] is not None else None for x in zip(*v, strict=True)]
        for k, v in groups.items()
    }
    return data, sealed, context


def cross(groups, models, parts, fits, ctx, design):
    answers = {}
    trusts = {}
    errors = []
    core = models["adjust"]
    READERS = initial.READERS
    for key, data in groups.items():
        values = {}
        post = {}
        for tag, kind, g in (
            ("trust", "flat", fits["flat"][0]),
            ("off", "flat", 0),
            ("wide", "full", fits["full"][0]),
            ("direct", "full", 0),
        ):
            reader = READERS[tag]
            pair = initial.single(data[0]) if tag == "direct" else parts
            y, w, states = design.roll(data, core, kind, pair, g)
            if tag == "direct":
                direct = b.forward(data, core, "full", 0)
                errors.append(agree(y, direct))
                assert torch.equal(rank(y), rank(direct))
                y = direct
            for i, (info, _, _) in enumerate(ctx):
                if info is None:
                    continue
                info = window(info, key)
                assert set(info["tables"]) == set(READERS)
                t = info["t"]
                rec = info["tables"][tag]
                j = info["actions"].get(key, -1)
                idx = 0
                if j < 0:
                    trust, vec = rec["base"], rec["basic"]
                else:
                    bit = info["bits"][j]
                    idx = 1 + 2 * j + bit
                    trust, vec = rec["menus"][j][3][bit]
                errors.extend(
                    [
                        abs(w[i, t].item() - trust),
                        abs(w[i, t - 1].item() - rec["initial"]),
                        (y[i, t] - y.new_tensor(vec)).abs().max().item(),
                    ]
                )
                assert a.q.rank(np.array(vec)) == a.q.rank(y[i, t].numpy())
                if t < 19:
                    for col, series in states.items():
                        errors.append(
                            (series[i, t + 1] - y.new_tensor(rec[col][idx]))
                            .abs()
                            .max()
                            .item()
                        )
            values[reader] = y
            post[reader] = w
        values["calculator"] = a.r.forward(
            data, core, torch.from_numpy(models["calculator"]), "stateless", 1.0
        )
        for val in values.values():
            rank(val)
        answers[key] = values
        trusts[key] = post
    for key, values in answers.items():
        mask = torch.tensor(
            [
                [
                    info is None
                    or t < window(info, key)["t"]
                    or info["actions"].get(key, -1) < 0
                    for t in range(20)
                ]
                for info, _, _ in ctx
            ]
        )
        for reader, y in values.items():
            errors.append(agree(y[mask], answers["skip"][reader][mask]))
    assert max(errors) < 1e-10
    return answers, trusts, errors


def study(seeds, design=None):
    if design is None:
        design = Deferred()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = e.train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    learned = initial.fit(first + 90000, coef, models, fits, n, design)
    datasets, sealed, ctx = acquire(
        first, coef, models, fits, n, design.selector(learned), design.eligible()
    )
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
    values, trusts, checks = cross(datasets, models, parts, fits, ctx, design)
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
    gold = targets(sealed, y)
    return {
        "learned": learned,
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
        "histories": [
            [info["t"] if info else -1, any(flips)] for info, flips, _ in ctx
        ],
        "damage": [sum(flips) for _, flips, _ in ctx],
        "fit": coef.tolist(),
        "weights": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
