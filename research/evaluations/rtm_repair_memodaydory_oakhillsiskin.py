"""Learn a verification value relative to spending no extra request."""

import json
from itertools import product
from typing import ClassVar

import numpy as np
import rtm_repair_memodaydory_firriverfinch as e
import torch
from rtm_repair_memodaydory_ashportmerlin import (
    TRAIN,
    a,
    agree,
    b,
    choose,
    evaluate,
    past,
    prefix,
    preview,
    prior,
    rank,
    roll,
    targets,
    visible,
)
from rtm_repair_memodaydory_daisyshoaltern import answer

SEEDS = range(348101001, 348101009)
EPS = 1.0e-12
READERS = {"trust": "memory", "off": "off", "wide": "wide", "direct": "adjust"}


def single(p):
    return p, p, p.new_zeros(len(p))


def fit_linear(x, y):
    center = x.mean(0)
    scale = x.std(0)
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > EPS)
    X = (x - center) * inv
    coef = np.linalg.solve(
        X.T @ X + (0.1 * len(y)) * np.eye(x.shape[1]), X.T @ (y - y.mean())
    )
    weight = coef * inv
    intercept = float(y.mean() - center @ weight)
    residual = x @ weight + intercept - y
    assert (
        abs(residual.mean()) < 1.0e-10
        and max(abs(X.T @ residual / len(y) + 0.1 * coef)) < 1.0e-10
    )
    return [intercept, weight.tolist(), scale.tolist()]


def linear(x, model):
    return model[0] + x @ np.array(model[1])


def threshold(values, count):
    ordered = sorted(float(x) for x in values)
    candidates = [(0, ordered[-1]), (len(ordered), ordered[0] - 1.0)]
    for i, v in enumerate(ordered[:-1]):
        if ordered[i + 1] > v:
            candidates.append((len(ordered) - 1 - i, (v + ordered[i + 1]) * 0.5))
    calls, cut = min(candidates, key=lambda pair: (abs(pair[0] - count), pair[0]))
    assert sum(x > cut for x in ordered) == calls
    return cut, calls


def gain(table):
    return max(row[7] for row in table["menus"])


def decide(table, v, cut=EPS):
    return choose(table, v) if max(v) > cut else -1


def before(snapshot, mask, regular):
    x, w = snapshot
    z, probs = answer(x, mask, *regular)
    weights = np.array([w, 1 - w])
    return (weights @ probs / (weights @ z)).tolist()


class Design:
    # table, feature, target reader, last included relative step
    rules: ClassVar = {
        "trust": ("trust", 0, "memory", 3),
        "cheap": ("trust", None, "memory", 3),
        "now": ("trust", 0, "memory", 0),
        "neutral": ("trust", 1, "memory", 3),
        **{k: (k, 0, "memory", 3) for k in ("off", "wide", "direct")},
        **{k + "_self": (k, 0, READERS[k], 3) for k in ("off", "wide", "direct")},
    }
    extra = ("fixed", "always", "calculator", "rate")

    def roll(self, *args):
        y, w, m = roll(*args)
        return y, w, {"marginal": m}

    def project(self, s, mask, regular, menus, parts, core, signs, gamma):
        future, marginal = preview(s, mask, regular, menus, parts, core, signs, gamma)
        return {"future": future, "marginal": marginal}

    def features(self, table, t, index):
        base = table["basic"]
        first = np.array(
            [
                [r[1] - max(base), r[7], 1 - sum(x * x for x in base)]
                for r in table["menus"]
            ]
        )
        if index is None:
            return first
        v = np.asarray(table["future"])[:, index] if t < 19 else np.zeros(3)
        return np.column_stack([first, v])

    def predict(self, tables, t, weights):
        scores = {}
        for k, (tag, index, _, _) in self.rules.items():
            scores[k] = linear(self.features(tables[tag], t, index), weights[k])
        return scores

    def calibrate(self, train, weights):
        calls = 0
        gaps = []
        for _, info in train:
            tables = info["tables"]
            scores = self.predict(tables, info["t"], weights)["trust"]
            calls += int(max(scores) > EPS)
            gaps.append(gain(tables["trust"]))
        cut, n = threshold(gaps, calls)
        return {"cut": cut, "planned": calls, "matched": n}

    def choices(self, tables, t, old, learned):
        scores = self.predict(tables, t, learned["weights"])
        main = tables["trust"]
        best = choose(main, scores["trust"])
        frozen = linear(self.features(main, t, 1), learned["weights"]["trust"])
        actions = {k: decide(tables[self.rules[k][0]], v) for k, v in scores.items()}
        actions.update(
            fixed=decide(main, frozen),
            always=best,
            calculator=old,
            rate=best if gain(main) > learned["gate"]["cut"] else -1,
        )
        return actions

    def selector(self, learned=None):
        def select(
            p, ar, seq, coef, models, fits, mask, regular, menus, incumbent, sign
        ):
            parts = prior.split([ar], coef)
            signs = [item[0][6] for item in seq[-2:]] + [sign]
            tables = {}
            for tag, kind, g in (
                ("trust", "flat", fits["flat"][0]),
                ("off", "flat", 0),
                ("wide", "full", fits["full"][0]),
                ("direct", "full", 0),
            ):
                pair = single(torch.from_numpy(p[None])) if tag == "direct" else parts
                s = prefix(p, ar, seq, models["adjust"], pair, kind, g)
                table = evaluate(s, mask, regular, menus)
                table["basic"] = before(s, mask, regular)
                table.update(
                    self.project(
                        s, mask, regular, menus, pair, models["adjust"], signs, g
                    )
                )
                tables[tag] = table
            if learned is None:
                return dict(zip(TRAIN, range(3), strict=True)), tables
            return self.choices(tables, len(seq), incumbent, learned), tables

        select.arms = TRAIN if learned is None else (*self.rules, *self.extra)
        assert len(select.arms) == len(set(select.arms)) and "skip" not in select.arms
        return select


def observe(seed, k, kind, interrupt, coef, flips, models, fits, selector):
    pattern = a.schedule(seed, k)
    events = a.release(seed, k, kind, interrupt, a.x.truth(seed, k), seed, pattern)
    ar, logs = a.transfer(events, k % 2, flips)
    p = a.initial(ar, coef)
    fixed = a.moments(p)
    bank = a.model.make_bank(p, ar, models, a.PATHS, a.r.State)
    stream = []
    replies = {}
    info = None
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
        if info is None:
            if a.surprise(t, mass):
                cells, menus = a.panels(
                    board, scout, masked, *pre[:2], i, y, pre[2][:, i, y], pre[4]
                )
                old = a.decide(bank, mask, menus, models, a.choose)[0]["calculator"]
                active = selector.arms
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
                assert set(actions) == set(active) and not service.verify.used
                bits = {}
                for tag in active:
                    action = actions[tag]
                    assert action in (-1, 0, 1, 2)
                    if action < 0:
                        continue
                    bit = service.verify.ask(tag, cells[action])
                    assert bit == bits.setdefault(action, bit)
                    ev, tab = menus[action][bit]
                    replies[tag] = ((*row[:3], ev, *row[4:]), mask, (ev, known, tab))
                assert {k for k, v in actions.items() if v >= 0} == service.verify.used
                info = {
                    "t": t,
                    "tables": tables,
                    "actions": actions,
                    "bits": bits,
                    "calls": sorted(service.verify.used),
                }
            else:
                for tag in a.READERS:
                    bank[tag].see(*record)
        stream.append(record)
    assert len(stream) == 20
    return p, ar, logs, stream, info, replies


def acquire(first, coef, models, fits, n, selector):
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
        )
        common = visible(p, ar, stream)
        for key in arms:
            seq = list(stream)
            if key in replies:
                seq[info["t"]] = replies[key]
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
            pair = single(data[0]) if tag == "direct" else parts
            y, w, states = design.roll(data, core, kind, pair, g)
            if tag == "direct":
                direct = b.forward(data, core, "full", 0)
                errors.append(agree(y, direct))
                assert torch.equal(rank(y), rank(direct))
                y = direct
            for i, (info, _, _) in enumerate(ctx):
                if info is None:
                    continue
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
                    info is None or t < info["t"] or info["actions"].get(key, -1) < 0
                    for t in range(20)
                ]
                for info, _, _ in ctx
            ]
        )
        for reader, y in values.items():
            errors.append(agree(y[mask], answers["skip"][reader][mask]))
    assert max(errors) < 1e-10
    return answers, trusts, errors


def fit(first, coef, models, fits, n, design):
    groups, sealed, ctx = acquire(first, coef, models, fits, n, design.selector())
    parts = prior.split([ar for _, _, ar in ctx], coef)
    values, _, errors = cross(groups, models, parts, fits, ctx, design)
    gold = targets(sealed, values["trust"]["memory"])
    truth = torch.eye(4, dtype=parts[0].dtype)[gold]
    losses = {
        k: {tag: (y - truth).square().sum(-1) for tag, y in v.items()}
        for k, v in values.items()
    }
    train = [(i, info) for i, (info, _, _) in enumerate(ctx) if info is not None]
    weights = {}
    train_rows = {}
    for k, (tag, index, reader, horizon) in design.rules.items():
        x = []
        y = []
        for i, info in train:
            t = info["t"]
            x.append(design.features(info["tables"][tag], t, index))
            y.append(
                [
                    (losses["skip"][reader] - losses[name][reader])[
                        i, t : t + horizon + 1
                    ]
                    .sum()
                    .item()
                    for name in TRAIN
                ]
            )
        x = np.concatenate(x)
        y = np.concatenate(y)
        weights[k] = fit_linear(x, y)
        train_rows[k] = [x.tolist(), y.tolist()]
    gate = design.calibrate(train, weights)
    return {
        "weights": weights,
        "rows": train_rows,
        "gate": gate,
        "calls": 3 * len(train),
        "histories": len(train),
        "max_error": max(errors),
        "rules": design.rules,
    }


def study(seeds, design=None):
    if design is None:
        design = Design()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = e.train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    learned = fit(first + 90000, coef, models, fits, n, design)
    datasets, sealed, ctx = acquire(
        first, coef, models, fits, n, design.selector(learned)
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
