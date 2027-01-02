"""Learn which single recheck will improve the next three answers."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_firriverfinch as e
import torch
from rtm_repair_memodaydory_cloudgateibis import base
from rtm_repair_memodaydory_flowervalleykite import (
    a,
    agree,
    b,
    evaluate,
    past,
    pick,
    prefix,
    prior,
    rank,
    targets,
    visible,
)

SEEDS = range(346701001, 346701009)
ARMS = (
    "trust",
    "three",
    "neutral",
    "off",
    "wide",
    "off_self",
    "wide_self",
    "answer",
    "information",
    "greedy",
    "calculator",
)
TRAIN = ("trust", "second", "third")
ENABLED = ("trust", "off", "wide")
RULES = {
    "trust": ("trust", 3, "memory"),
    "three": ("trust", None, "memory"),
    "neutral": ("trust", 4, "memory"),
    "off": ("off", 3, "memory"),
    "wide": ("wide", 3, "memory"),
    "off_self": ("off", 3, "off"),
    "wide_self": ("wide", 3, "wide"),
}


def preview(snapshot, mask, regular, menus, parts, core, signs, gamma):
    # Seven possible observations. Only the current sign and two preceding ones are needed.
    state, w = snapshot
    x = torch.from_numpy(state)
    p = torch.cat(parts[:2])
    source = [regular[0]] + [ev for menu in menus for ev, _ in menu]
    obs = torch.from_numpy(
        np.stack([np.stack([ev, a.q.swap(ev, mask)]) for ev in source])
    )
    raw = x[None] * obs[:, None, None]
    z = raw.sum((2, 3, 4, 5))
    weight = z * p.new_tensor([w, 1 - w])
    prob = weight.sum(1)
    q = weight / prob[:, None].clamp_min(1.0e-100)
    assert (prob[1:].reshape(3, 2).sum(1) - prob[0]).abs().max() < 1e-10
    post = raw / z[..., None, None, None, None].clamp_min(1.0e-100)
    scale, lag, fade = p.new_tensor(core[:3]).sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    now = post.sum((3, 4, 5))
    previous = x.sum((2, 3, 4))
    feat = torch.stack(
        [
            torch.ones_like(z),
            2 * z - 1,
            now.square().sum(-1),
            (now - previous).abs().sum(-1),
        ],
        -1,
    )
    rate = (fade * (feat @ p.new_tensor(core[3:])).sigmoid())[
        ..., None, None, None, None
    ]
    prior_mass = p.new_tensor(base.MASS)[:, None, None, None]
    after = (1 - rate) * post + rate * prior_mass * post.sum(2, keepdim=True)
    moved = 0.9 * after + 0.05 * (
        after[:, :, :, :, base.GROUP[1]] + after[:, :, :, :, base.GROUP[2]]
    )
    hist = p.new_tensor([2 * int(s) - 1 for s in signs[::-1]])[None].expand(2, -1)
    orig = base.switches(p, scale, lag, hist)
    diff = q[:, 0] - parts[2].sigmoid()
    delta = torch.stack([diff, -diff], 1)[:, :, None, None]
    forecasts = []
    for strength in (gamma, 0):
        f = b.modify(orig[None], delta, strength)[..., None, None]
        # The compact projection keeps this marginal.
        next_state = ((1 - f) * moved + f * moved.flip(-1)).sum(2)
        mixed = (next_state * q[..., None, None, None]).sum(1).flatten(1)
        assert (mixed.sum(-1)[prob > 0] - 1.0).abs().max() < 1e-10
        forecasts.append(mixed)
    distance = torch.stack([(m[1:] - m[:1]).square().sum(-1) for m in forecasts], 1)
    avg = ((prob[1:, None] / prob[0]) * distance).reshape(3, 2, 2).sum(1)
    return avg.tolist(), forecasts[0].tolist()


def features(table, index):
    first = np.array([[r[0], r[1], r[7]] for r in table["menus"]])
    if index is not None:
        first = np.column_stack([first, np.asarray(table["future"])[:, index - 3]])
    return first - first.mean(0)


def ridge(x, y):
    scale = np.sqrt(np.mean(x * x, axis=0))
    inv = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale > 1e-12)
    X = x * inv
    coef = np.linalg.solve(X.T @ X + (0.1 * len(y)) * np.eye(x.shape[1]), X.T @ y)
    assert np.max(np.abs(X.T @ (X @ coef - y) / len(y) + 0.1 * coef)) < 1e-10
    return (coef * inv).tolist(), scale.tolist()


def choose(table, score):
    candidates = np.where(score >= max(score) - 1.0e-12)[0]
    hit = max(table["menus"][i][1] for i in candidates)
    return next(int(i) for i in candidates if table["menus"][i][1] >= hit - 1.0e-12)


def selector(coefs=None):
    def select(p, ar, seq, coef, models, fits, mask, regular, menus, incumbent, sign):
        parts = prior.split([ar], coef)
        tables = {}
        signs = [item[0][6] for item in seq[-2:]] + [sign]
        for tag, kind, g in (
            ("trust", "flat", fits["flat"][0]),
            ("off", "flat", 0),
            ("wide", "full", fits["full"][0]),
        ):
            s = prefix(p, ar, seq, models["adjust"], parts, kind, g)
            table = evaluate(s, mask, regular, menus)
            table["future"], table["marginal"] = preview(
                s, mask, regular, menus, parts, models["adjust"], signs, g
            )
            tables[tag] = table
        if coefs is None:
            return dict(zip(TRAIN, range(3), strict=True)), tables
        main = tables["trust"]
        actions = {
            "answer": pick(main, [2, 1, 0]),
            "information": pick(main, [0, 1]),
            "greedy": pick(main, [1]),
            "calculator": incumbent,
        }
        for k, (tag, j, _) in RULES.items():
            table = tables[tag]
            scores = features(table, j) @ np.array(coefs[k][0])
            actions[k] = choose(table, scores) if len(seq) < 19 else pick(table, [1])
        return actions, tables

    select.arms = TRAIN if coefs is None else ARMS
    return select


def roll(data, core, kind, parts, gamma):
    yes, no, initial = parts
    inputs = [
        torch.cat([yes, no]),
        *(None if x is None else torch.cat([x, x]) for x in data[1:]),
    ]
    logits = initial
    levels = []
    marginals = []

    def update(f, score, alpha, effect, state, obs, **kwargs):
        nonlocal logits
        w = logits.sigmoid()[:, None]
        u, v = state.sum(1).flatten(1).chunk(2)
        marginals.append(w * u + (1 - w) * v)
        left, right = (state * obs[:, None]).sum((1, 2, 3, 4)).log().chunk(2)
        logits = logits + (left - right)
        diff = logits.sigmoid() - initial.sigmoid()
        levels.append(logits.sigmoid())
        return b.modify(f, torch.cat([diff, -diff])[:, None, None], alpha)

    y = b.forward(inputs, core, kind, gamma, op=update)
    w = torch.stack(levels, 1)
    return e.mix(y, w), w, torch.stack(marginals, 1)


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
                    bit = service.verify.ask(tag, cells[action])
                    assert bit == bits.setdefault(action, bit)
                    ev, tab = menus[action][bit]
                    replies[tag] = ((*row[:3], ev, *row[4:]), mask, (ev, known, tab))
                assert set(actions) == service.verify.used
                info = {"t": t, "tables": tables, "actions": actions, "bits": bits}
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


def cross(groups, models, parts, fits, ctx):
    answers = {}
    trusts = {}
    errors = []
    core = models["adjust"]
    for key, data in groups.items():
        values = {}
        post = {}
        for tag, kind, gamma in (
            ("memory", "flat", fits["flat"][0]),
            ("off", "flat", 0),
            ("wide", "full", fits["full"][0]),
        ):
            y, w, states = roll(data, core, kind, parts, gamma)
            for r, (info, _, _) in enumerate(ctx):
                if info is None or info["t"] == 19:
                    continue
                idx = 0
                if key != "skip":
                    j = info["actions"][key]
                    idx = 1 + 2 * j + info["bits"][j]
                table = info["tables"]["trust" if tag == "memory" else tag]
                actual = states[r, info["t"] + 1]
                err = (
                    (actual - actual.new_tensor(table["marginal"][idx]))
                    .abs()
                    .max()
                    .item()
                )
                assert err < 1.0e-10
                errors.append(err)
            values[tag] = y
            post[tag] = w
        values["adjust"] = b.forward(data, core, "full", 0)
        values["calculator"] = a.r.forward(
            data, core, torch.from_numpy(models["calculator"]), "stateless", 1.0
        )
        for val in values.values():
            rank(val)
        for i, (info, _, _) in enumerate(ctx):
            if info is None:
                continue
            t = info["t"]
            assert set(info["tables"]) == {"trust", "off", "wide"}
            for table_key, reader in (
                ("trust", "memory"),
                ("off", "off"),
                ("wide", "wide"),
            ):
                record = info["tables"][table_key]
                if key == "skip":
                    assert abs(post[reader][i, t].item() - record["base"]) < 1e-10
                    continue
                choice = info["actions"][key]
                bit = info["bits"][choice]
                trust, vec = record["menus"][choice][3][bit]
                assert abs(post[reader][i, t].item() - trust) < 1e-10
                assert abs(post[reader][i, t - 1].item() - record["initial"]) < 1e-10
                err = (
                    (values[reader][i, t] - data[0].new_tensor(vec)).abs().max().item()
                )
                assert err < 1e-10 and a.q.rank(np.array(vec)) == a.q.rank(
                    values[reader][i, t].numpy()
                )
                errors.append(err)
        answers[key] = values
        trusts[key] = post
    mask = torch.tensor(
        [[info is None or t < info["t"] for t in range(20)] for info, _, _ in ctx]
    )
    for key, values in answers.items():
        for reader, y in values.items():
            errors.append(agree(y[mask], answers["skip"][reader][mask]))
    return answers, trusts, errors


def fit(first, coef, models, fits, n):
    groups, sealed, ctx = acquire(first, coef, models, fits, n, selector())
    parts = prior.split([ar for _, _, ar in ctx], coef)
    values, _, errors = cross(groups, models, parts, fits, ctx)
    gold = targets(sealed, values["trust"]["memory"])
    truth = torch.eye(4, dtype=parts[0].dtype)[gold]
    losses = {
        k: {tag: (y - truth).square().sum(-1) for tag, y in v.items()}
        for k, v in values.items()
    }
    valid = [
        (i, info)
        for i, (info, _, _) in enumerate(ctx)
        if info is not None and info["t"] < 19
    ]
    coefs = {}
    for k, (tag, index, reader) in RULES.items():
        x = []
        y = []
        for i, info in valid:
            table = info["tables"][tag]
            x.append(features(table, index))
            start = info["t"] + 1
            diff = np.array(
                [
                    (losses["skip"][reader] - losses[name][reader])[
                        i, start : start + 3
                    ]
                    .mean()
                    .item()
                    for name in TRAIN
                ]
            )
            y.append(diff - diff.mean())
        coefs[k] = ridge(np.concatenate(x), np.concatenate(y))
    calls = 3 * sum(info is not None for info, _, _ in ctx)
    return {
        "weights": coefs,
        "calls": calls,
        "histories": len(valid),
        "max_error": max(errors),
    }


def study(seeds):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    fits, count = e.train(first + 80000, coef, models, n)
    gamma = fits["flat"][0]
    learned = fit(first + 90000, coef, models, fits, n)
    datasets, sealed, ctx = acquire(
        first, coef, models, fits, n, selector(learned["weights"])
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
    values, trusts, checks = cross(datasets, models, parts, fits, ctx)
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
