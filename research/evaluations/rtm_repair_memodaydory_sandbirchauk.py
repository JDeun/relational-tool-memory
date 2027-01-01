"""Evaluate public readouts with and without within-bit information from a proposed reply."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import torch
from rtm_repair_memodaydory_cedarplainpitta import (
    EPS,
    Projection,
    Shared,
    a,
    advance,
    agree,
    archive,
    assess,
    blocks,
    first_best,
    forward,
    incoming,
    init_live,
    join,
    learned,
    mix,
    old,
    proposal,
    rank,
    short_path,
    stack,
    targets,
    train,
    training,
    update,
    visible,
)
from rtm_repair_memodaydory_copperelmwren import counts, examples, opportunity_features
from rtm_repair_memodaydory_laurelbanktern import compact, prior
from rtm_repair_memodaydory_mistcedarwren import Revision, checked, compare
from rtm_repair_memodaydory_redriverpipit import Conditional
from rtm_repair_memodaydory_sageharborwren import (
    ARMS as ACTIVE,
)
from rtm_repair_memodaydory_sageharborwren import (
    PLANS,
    Selector,
    crossed,
    opportunity,
    prefix,
    scores,
)
from rtm_repair_memodaydory_topazwoodauk import Answer, Reader, prefer

REDUCED = ("thin_old", "thin_new")
ARMS = (*ACTIVE, *REDUCED)
SEEDS = range(408101001, 408101009)


def divide(a, b):
    return np.divide(
        a, b, out=np.zeros(np.broadcast_shapes(a.shape, b.shape)), where=b > 0
    )


def bit_only(full):
    # Preserve both the (reply,bit) and (state,wire,bit) marginal tables.
    total = full.sum(1, keepdims=True)
    weight = full.sum((2, 3), keepdims=True)
    thin = total * divide(weight, weight.sum(1, keepdims=True))
    assert np.max(abs(thin.sum(1) - total[:, 0])) < 1e-10
    assert np.max(abs(thin.sum((2, 3), keepdims=True) - weight)) < 1e-10
    return thin


def translate(full, masks, tables):
    assert masks.shape == (2, 10) and tables.shape == (2, 20, 4)
    assert tables.min() >= -1e-10 and np.max(abs(tables.sum(-1) - 1)) < 1e-10
    result = []
    for mask, table in zip(masks, tables, strict=True):
        folded = full[:, :, 0] + np.where(
            mask[:, None], full[:, :, 1, :, ::-1], full[:, :, 1]
        )
        result.append(folded.reshape(3, 2, 20) @ table)
    out = np.stack(result, 1)
    assert np.max(abs(out.sum(-1) - full.sum((2, 3, 4))[:, None])) < 1e-10
    return out


def gains(panels):
    assert panels.shape == (3, 2, 2, 4)
    accuracy = panels.max(-1).sum(2) - panels.sum(2).max(-1)
    confidence = divide((panels**2).sum(-1), panels.sum(-1)).sum(2) - (
        panels.sum(2) ** 2
    ).sum(-1)
    assert min(accuracy.min(), confidence.min()) > -1e-10
    return accuracy.mean(1).clip(min=0), confidence.mean(1).clip(min=0)


class Future:
    name = "past_accuracy"

    def scores(self, now, panels):
        return gains(panels)[0].tolist()


def simulate(core, signs, left, raw, likelihood):
    # Conditional on public evidence only. Per-hypothesis transition precedes mixing.
    m = left.sum(1)
    assert np.max(abs(m - raw.sum(2))) < 1e-10
    weighted = np.einsum("hswi,kswi->khsi", raw, likelihood)
    z = weighted.sum((2, 3))
    denom = z[:, :, None, None, None]
    obs = np.divide(weighted, m[None], out=np.zeros_like(weighted), where=m[None] > 0)
    tmp = obs[:, :, None] * left[None]
    post = np.divide(tmp, denom, out=np.zeros_like(tmp), where=denom > 0)
    assert np.max(abs(post.sum((2, 3, 4)) - (z > 0))) < 1e-10
    now = post.sum((3, 4))
    old = left.sum((2, 3))
    info = np.stack(
        (np.ones_like(z), 2 * z - 1, (now**2).sum(2), abs(now - old).sum(2)), axis=-1
    )
    scale, lag, fade = np.array([0.8, 0.8, 0.5]) / (1 + np.exp(-np.asarray(core[:3])))
    reset = (fade / (1 + np.exp(-(info @ np.asarray(core[3:])))))[
        :, :, None, None, None
    ]
    initial = np.asarray(arena.base.MASS)[None, None, :, None, None]
    after = post * (1 - reset) + post.sum(2, keepdims=True) * initial * reset
    edge = np.array(
        [
            [
                0.42 - 0.5 * x
                for x in [
                    scale * (2 * s - 1),
                    scale * (1 - 2 * s),
                    0,
                    *[k * lag * x for k in (1, -1) for x in signs],
                ]
            ]
            for s in range(2)
        ]
    ).T[..., None]
    nxt = (after * (1 - edge) + (after * edge)[..., ::-1]).sum((2, 3))
    obs_weight = raw[None] * likelihood[:, None]
    conditional = divide(obs_weight, weighted[:, :, :, None, :])
    neighbors = ([1, 0, 2, 3, 4, 7, 8, 5, 6, 9], [2, 1, 0, 3, 7, 5, 9, 4, 8, 6])
    wire = 0.9 * conditional + 0.05 * sum(
        np.take(conditional, p, axis=3) for p in neighbors
    )
    stay = (after * (1 - edge)).sum(2)[:, :, :, None, :]
    flip = (after * edge).sum(2)[:, :, :, None, :]
    exact = stay * wire + (flip * wire)[..., ::-1]
    assert np.max(abs(exact.sum((2, 3)) - nxt)) < 1e-10
    return z, nxt, exact


def lookahead(
    method,
    t,
    core,
    signs,
    left,
    raw,
    q,
    z,
    mask,
    obs,
    menus,
    option,
    current,
    masks,
    tables,
):
    e = np.stack([obs, *[ev for menu in menus for ev, _ in menu]])
    assert e.shape == (7, 10, 2) and e.min() >= 0
    likelihood = np.stack((e, np.where(mask[None, :, None], e[:, :, ::-1], e)), 1)
    mass, nxt, exact = simulate(core, signs, left, raw, likelihood)
    assert np.max(abs(mass[0] - z)) < 1.0e-10
    weighted = mass * (q / z)
    joint = (weighted[..., None] * nxt).sum(1)
    assert np.max(abs(joint[0].sum() - 1.0)) < 1e-10
    forecasts = joint[1:].reshape(3, 2, 2)
    assert (
        np.max(
            abs(weighted[1:].reshape(3, 2, 6) - np.asarray([p[2] for p in option[1]]))
        )
        < 1.0e-10
    )
    assert np.max(abs(forecasts.sum((1, 2)) - 1)) < 1e-10
    now = np.array([v[0] for v in option[1]])
    state = (exact * weighted[:, :, None, None, None]).sum(1)
    assert np.max(abs(state.sum((1, 2)) - joint)) < 1e-10
    full = state[1:].reshape(3, 2, 2, 10, 2)
    thin = bit_only(full)
    panels = translate(full, masks, tables)
    reduced = translate(thin, masks, tables)
    assert np.max(abs(panels.sum(2) - reduced.sum(2))) < 1e-10
    scores = method.scores(now, panels)
    minimal = method.scores(now, reduced)
    alt = int(prefer(minimal, current))
    action = int(prefer(scores, current))
    audit = [
        t,
        signs.tolist(),
        left.tolist(),
        raw.tolist(),
        q.tolist(),
        z.tolist(),
        np.asarray(mask, dtype=int).tolist(),
        e.tolist(),
        option[1],
        joint.tolist(),
        list(map(float, scores)),
        current,
        action,
    ]
    audit.append(
        [
            masks.astype(int).tolist(),
            tables.tolist(),
            state.tolist(),
            panels.tolist(),
            reduced.tolist(),
            list(map(float, minimal)),
            alt,
        ]
    )
    return action, alt, audit


def acquire(first, n, coef, core, rule, selector, method):
    selected = {}
    assert rule is not None
    arms = ARMS if selector is not None else PLANS
    online_key = "memory" if selector is not None else "plan"
    question = Answer()
    bank = []
    initial = []
    records = []
    for i, k in product(range(n), range(8)):
        seed = first + i
        flips = a.model.damage(seed, k, a.model.variant(first, k, i))
        events = a.release(
            seed,
            k,
            a.q.u.KINDS[(i + k) % 4],
            (i + k) % 8 >= 4,
            a.x.truth(seed, k),
            seed,
            a.schedule(seed, k),
        )
        ar, logs = a.transfer(events, k % 2, flips)
        p = a.initial(ar, coef)
        initial.append(p)
        records.append((ar, tuple(map(bool, flips)), []))
        bank.append((events, k % 2, logs))
    parts = archive(records, coef)
    live = init_live([v[0] for v in records], coef)
    reader = Reader([v[0] for v in records], coef)
    choices = {k: [None] * len(records) for k in arms}
    m = len(records)
    base = [[] for _ in bank]
    replacements = {key: {} for key in arms}
    decisions = {key: {} for key in arms}
    signals = [[] for _ in bank]
    forecasts = [[] for _ in bank]
    paths = [[] for _ in bank]
    l, r, alpha = incoming(parts)

    evidence = []
    masks = []
    maps = []
    signs = stack(
        [np.array([2 * int(v[2]) - 1 for v in ar], dtype=float) for ar, _, _ in records]
    )
    moments = [a.moments(p) for p in initial]
    p0 = stack(initial)
    for t in range(20):
        batch = {}
        for i, (events, flag, _) in enumerate(bank):
            event = next(events)
            board, scout, service, _, masked = event
            pre = a.prepare(event, a.x.law(flag))
            assert len(service.calls["same"]) == 1 and not service.verify.used
            row, known = a.q.tools.observe(event, pre, 2)
            mask = a.q.bits(event)[2]
            assert len(service.calls["same"]) == 2 and service.calls["same"][1][0] == 2
            pack = a.q.v.packet(row, known, pre[2])
            base[i].append((row, mask, pack))
            _, moments[i], _, mass = a.transition(moments[i], row, mask, pack)
            records[i][2].append(float(mass))
            if 2 <= t <= 16 and (any(i not in decisions[k] for k in arms)):
                bit = row[7][1]
                batch[i] = a.panels(
                    board, scout, masked, *pre[:2], 2, bit, pre[2][:, 2, bit], pre[4]
                )
        obs = stack([s[-1][0][3] for s in base])
        mask = stack([s[-1][1] for s in base]).bool()
        evidence.append(
            torch.stack([obs, torch.where(mask[..., None], obs.flip(-1), obs)], 1)
        )
        masks.append(mask)
        maps.append(stack([s[-1][2][2] for s in base]))
        signs = torch.cat(
            [signs, signs.new_tensor([[2 * int(s[-1][0][6]) - 1] for s in base])], 1
        )
        signal = torch.zeros(m, signs.shape[1], 41, dtype=signs.dtype)
        signal[..., 40] = signs
        partial = [
            p0,
            signal,
            None,
            torch.stack(evidence, 1),
            torch.stack(masks, 1),
            torch.stack(maps, 1),
            None,
            torch.stack(evidence, 1),
            None,
        ]
        todo = list(batch) if t >= 2 else list(range(m))
        live_ids = [i for i in range(m) if i not in decisions[online_key]]
        here = reader.begin(partial, t, live_ids)
        where = {i: j for j, i in enumerate(live_ids)}
        if not todo:
            reader.finish(partial, t, core, replacements[online_key])
            continue
        # advance updates live in place. Only save the pre-update cause rows for open histories.
        prior_left = live[1].view(m, 6, 9, 2, 2)[todo].numpy()
        raw6, q6, z6 = advance(live, partial, core, t, todo)
        previous, x = update(l, r, alpha, parts, partial, core, t, todo)
        if t < 2:
            reader.finish(partial, t, core, replacements[online_key])
            continue
        locked = []
        for j, i in enumerate(todo):
            cells, menus = batch[i]
            row, mask0, pack = base[i][-1]
            public = x[j].numpy()
            scores = assess(
                previous[j], float(public[9]), mask0, (row[3], pack[2]), menus, public
            )
            score2 = [float(v[0]) for v in scores]
            standard = int(first_best(score2))
            _, option = proposal(question, raw6[j], q6[j], z6[j], mask0, row[3], menus)
            if i in where:
                # Cross-check the live reader against a six-state, basic-only tape.
                _, online = proposal(
                    question, *(v[where[i]] for v in here), mask0, row[3], menus
                )
                assert np.max(abs(np.array(online[0]) - option[0])) < 1.0e-10
                assert (
                    max(
                        abs(u[0] - v[0])
                        for u, v in zip(online[1], option[1], strict=True)
                    )
                    < 1.0e-10
                )
                option = online
            score6 = [r[0] for r in option[1]]
            best6 = int(prefer(score6, standard))
            signals[i].append(opportunity_features(option))
            threshold = None
            chosen = {}
            if i not in decisions["reference"] and (t == 16 or max(score2) >= 0.0025):
                chosen["reference"] = standard
                chosen["cell"] = best6
            if i not in decisions["plan"]:
                threshold = rule.threshold(t, signals[i])
                if t == 16 or max(score6) >= threshold - EPS:
                    chosen.update(plan=best6, time=standard)
            paths[i].append([t, max(score2), score2, score6, threshold])
            if chosen:
                assert t >= 2 and partial[5].shape[1] == t + 1
                # Only basic readouts strictly before this tick.
                past_masks = partial[4][i, t - 2 : t].numpy()
                past_maps = partial[5][i, t - 2 : t].numpy()
                other, alt, proof = lookahead(
                    method,
                    t,
                    core,
                    signs[i, -3:].flip(0).numpy(),
                    prior_left[j],
                    raw6[j],
                    q6[j],
                    z6[j],
                    mask0,
                    row[3],
                    menus,
                    option,
                    best6,
                    past_masks,
                    past_maps,
                )
                forecasts[i].append(proof)
                if "reference" in chosen:
                    chosen.update(reference=best6, cell=other)
                if "plan" in chosen:
                    chosen.update(time=best6, plan=other)
                if selector is not None:
                    if "reference" in chosen:
                        chosen["thin_old"] = alt
                    if "plan" in chosen:
                        chosen["thin_new"] = alt
            if selector is not None and chosen and i not in selected:
                assert all(i not in d for d in decisions.values()) and i in where
                feat = opportunity(paths[i][-1], signals[i][-1])
                values = selector.predict(feat)
                picks = [int(first_best(z)) for z in values]
                selected[i] = (t, feat, values, picks)
            if i in selected:
                for candidate, index in zip(
                    ("memory", "self_direct"), selected[i][3], strict=True
                ):
                    if PLANS[index] in chosen:
                        chosen[candidate] = chosen[PLANS[index]]
            for key in chosen:
                choices[key][i] = option
            locked.append((i, chosen, scores))
        for i, chosen, scores in locked:
            cells, menus = batch[i]
            row, mask0, pack = base[i][-1]
            check = row[1].verify
            assert not check.used
            seen = {}
            for key, action in chosen.items():
                assert action in (0, 1, 2) and i not in decisions[key]
                bit = int(check.ask(key, cells[action]))
                assert bit == seen.setdefault(action, bit)
                ev, tab = menus[action][bit]
                assert np.min(ev) >= 0
                prob = scores[action][2][bit]
                assert prob > 0
                reply = ((*row[:3], ev, *row[4:]), mask0, (ev, pack[1], tab))
                replacements[key][i] = (t, reply)
                decisions[key][i] = [
                    t,
                    int(action),
                    bit,
                    float(prob),
                    float(scores[action][3][bit]),
                    (scores[action][4][bit] / prob).tolist(),
                    [[item[0], item[1]] for item in scores],
                ]
            assert check.used == set(chosen)
        reader.finish(partial, t, core, replacements[online_key])
    assert all(len(d) == m for d in decisions.values())
    combined = {}
    sealed = []
    for key in (*arms, "skip"):
        rows = []
        for i, seq in enumerate(base):
            ar = records[i][0]
            s = list(seq)
            if key != "skip":
                t, reply = replacements[key][i]
                assert [j for j, o in enumerate(seq) if key in o[0][1].verify.used] == [
                    t
                ]
                s[t] = reply
            frozen = visible(initial[i], ar, s)
            rows.append((*frozen[:7], partial[3][i : i + 1], None))
            if key == "reference":
                sealed.append((bank[i][2], s))
        combined[key] = join(rows)
    for u, v in zip(combined["skip"], partial, strict=True):
        if u is not None:
            assert torch.equal(u, v)
    calls = {k: [decisions[k][i] for i in range(m)] for k in arms}
    assert all(all(v is not None for v in c) for c in choices.values())
    if selector is None:
        return combined, sealed, records, calls, signals, paths, forecasts
    assert len(selected) == m
    for i in range(m):
        assert calls["time"][i][0] == calls["plan"][i][0]
        assert selected[i][:2] == prefix(paths[i], signals[i])
        for key, pick in zip(("memory", "self_direct"), selected[i][3], strict=True):
            source = PLANS[pick]
            assert calls[key][i] == calls[source][i]
            for t0, t1 in zip(combined[key], combined[source], strict=True):
                if t0 is not None:
                    assert torch.equal(t0[i], t1[i])
        assert calls["cell"][i][0] == calls["reference"][i][0]
        assert len(signals[i]) == max(calls[k][i][0] for k in arms) - 1
    return (
        combined,
        sealed,
        records,
        calls,
        signals,
        paths,
        choices,
        reader,
        [selected[i] for i in range(m)],
        forecasts,
    )


def fit_selector(first, n, coef, core, clock, selector, policy, method):
    groups, sealed, records, locked, signals, paths, forecasts = acquire(
        first + 40000, n, coef, core, clock, None, method
    )
    fixed = [prefix(p, e) for p, e in zip(paths, signals, strict=True)]
    x = np.array([f for _, f in fixed])
    init = prior([r[0] for r in records], coef)
    pred = []
    cost = []
    panels = []
    ordered = PLANS
    for key in ordered:
        data = groups[key]
        checks = locked[key]
        seen = (
            torch.arange(20)[None, :] == torch.tensor([c[0] for c in checks])[:, None]
        )
        small, _, rows = compact(data, core, init, seen, Projection())
        dense, _, other = compact(data, core, init, seen, Projection(), True)
        assert rows == other and agree(small[0], dense[0]) < 1.0e-10
        direct = blocks.b.forward(data, core, "full", 0)
        rank(direct)
        panels.append(policy.grid(data, core, init, checks))

        pred.append((small[0], direct))
        cost.append(sum(rows))
    # Gold is opened once, after all four pairs of training predictions are frozen.
    gold = targets(sealed, pred[0][0])
    calibration = policy.learn(panels, gold)
    hit = scores(pred, gold)
    fitted = selector.fit(x, hit)
    return {
        "rule": policy.name,
        "forecasts": forecasts,
        "calibration": calibration,
        "name": selector.name,
        "features": fixed,
        "paths": paths,
        "signals": signals,
        "checks": [locked[k] for k in ordered],
        "gold": gold.tolist(),
        "predictions": [[p.tolist() for p in pair] for pair in pred],
        "hit": hit.tolist(),
        "weights": fitted,
        "rows": cost,
    }


@torch.no_grad()
def study(seeds, method=None):
    if method is None:
        method = Future()
    policy = Revision()
    changes = {}
    selector = Selector()
    design = Projection()
    clock = Conditional()

    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    batch, certificate = examples(first, n, coef, core, clock)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), batch
    )
    extra, diary, witness = training(batch)
    fit = fit_selector(first, n, coef, core, clock, selector, policy, method)
    (
        groups,
        sealed,
        records,
        locked,
        signals,
        paths,
        options,
        reader,
        picked,
        forecasts,
    ) = acquire(first, n, coef, core, clock, selector, method)
    parts = archive(records, coef)
    skip = groups["skip"]
    frozen = {}
    mixed = {}
    for key in ARMS:
        data, calls = groups[key], locked[key]
        errors = []
        (
            x,
            route,
            idx,
            _,
            _,
            _,
        ) = blocks.inspect_route(data, core, parts, params, errors)
        pred, _ = blocks.alternatives(
            data, core, parts, params, x, idx, avg, fixed, errors
        )
        pred["router"] = route
        for k, (name, mode, ratio) in a.PATHS.items():
            pred["legacy_" + k] = a.r.forward(
                data, core, torch.from_numpy(models[name]), mode, ratio
            )
        pred["calibrated"] = a.r.forward(
            data, models["calibrated"], torch.zeros(80, dtype=x.dtype), "memory", 1.0
        )
        pred["pooled"] = old.full.explicit(data, core)[0]
        basic, _ = blocks.stream(skip, core, parts)
        pred["skip"] = mix(basic, basic[..., 10])
        for i, (t, _, _, _, prob, answer, _) in enumerate(calls):
            errors.extend(
                [
                    abs(float(x[i, t, 10]) - prob),
                    agree(x.new_tensor(answer), pred["weighted"][i, t]),
                ]
            )
        assert torch.equal(skip[3], data[7])
        pred["shared"] = Shared().run(x, extra["shared"])[0]
        pred["short_fit"] = short_path(x, extra["short_fit"])

        public = [r[0] for r in records]
        assert max(errors) < 1.0e-10
        if key in ("time", "cell", "plan", "self_direct", *REDUCED):
            mixed[key] = crossed(data, core, coef, public, calls, pred)
            v, changes[key], _ = compare(data, core, coef, public, calls, policy, key)
            mixed[key]["predictions"].update({k: p.tolist() for k, p in v.items()})
            continue
        action = forward(
            data, core, coef, public, calls, design, pred, errors, options[key]
        )
        v, changes[key], redo = compare(data, core, coef, public, calls, policy, key)
        pred.update(v)
        if key == "memory":
            recover = redo
            online = torch.stack(reader.trace, 1)
            assert torch.equal(online, pred["memory"])
            pred["memory"] = online
        assert max(errors) < 1.0e-10
        frozen[key] = pred, calls, errors, action, x[..., 10].tolist()
    query = frozen["memory"][0]

    def gather(choices, label):
        def at(i, k):
            if k == 0:
                return frozen["reference"][0][label][i]
            return query["memory"].new_tensor(mixed[PLANS[k]]["predictions"][label][i])

        return torch.stack([at(i, k) for i, k in enumerate(choices)])

    for field in (
        "once",
        "rolling",
        "full_joint",
        "updated",
        "read_only",
        "direct_policy",
        "precommit",
        "pre_read",
        "early",
        "own_early",
        "moment",
        "own_moment",
        "scratch",
        "own_scratch",
    ):
        checked(query[field], gather([p[3][0] for p in picked], field))
        value = gather([p[3][1] for p in picked], field)
        checked(value.new_tensor(mixed["self_direct"]["predictions"][field]), value)
    checked(query["memory"], query["baseline"])
    checked(query["disabled"], query["unrevised"])
    frozen["memory"][0]["repair_updated"] = recover(records)
    result = {}
    for key, (pred, calls, errors, action, trust) in frozen.items():
        details, states = action(records)
        for value in pred.values():
            rank(value)
        assert max(errors) < 1.0e-10
        result[key] = details, states
    gold = targets(sealed, frozen["reference"][0]["memory"])
    reports = {}
    for key, (pred, calls, errors, _, trust) in frozen.items():
        details, states = result[key]
        reports[key] = {
            "search": counts(calls),
            "stream_error": max(errors),
            "gold": gold.tolist(),
            "predictions": {k: v.tolist() for k, v in pred.items()},
            "checks": calls,
            "options": options[key],
            "trust": trust,
            "damage": [sum(bits) for _, bits, _ in records],
            "states": states,
            "errors": errors,
            "fit": coef.tolist(),
            "training": journal,
            "design": {
                "plan": design.name,
                "training": diary,
                "weights": {k: v.tolist() for k, v in extra.items()},
                "witness": witness,
            },
            "details": details,
            "params": {k: v.tolist() for k, v in params.items()},
            "common": {k: v.tolist() for k, v in models.items()},
            "fixed": fixed,
            "block_train": training_error,
            "mean": avg.tolist(),
        }

    z = reports["memory"]
    z["reference"] = reports["reference"]
    assert reader.states == z["states"][0] and reader.rows == z["details"]["rows"]
    z.update(
        update=changes,
        method=policy.name,
        selector=fit,
        chosen=picked,
        crossed=mixed,
        clock=certificate,
        signals=signals,
        acquisition=method.name,
        forecasts=forecasts,
        paths=paths,
        online={"rows": reader.rows, "hashes": reader.states},
    )
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
