"""Preserve evidence about a past archive without changing the forecasting clock."""

import json
from itertools import product

import numpy as np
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
from rtm_repair_memodaydory_copperelmwren import counts, opportunity_features
from rtm_repair_memodaydory_hazelriverdove import digest
from rtm_repair_memodaydory_laurelbanktern import compact, prior
from rtm_repair_memodaydory_redriverpipit import Conditional
from rtm_repair_memodaydory_topazwoodauk import Answer, Reader, prefer

SEEDS = range(378501001, 378501009)
ARMS = ("memory", "reference", "time", "cell", "free")


class Protected(Conditional):
    name = "protected"


def trust(q0, rows):
    components = np.array(rows)
    mass = components.sum(1)
    assert (
        abs(mass.sum() - 1.0) < 1.0e-10 and abs(components[:, 0].sum() - q0) < 1.0e-10
    )
    z = components[:, 0]
    gain = sum((v / p - q0) ** 2 * p for p, v in zip(mass, z, strict=True) if p > 0)
    # Difference between prior and expected posterior variance.
    remaining = sum(v * (1.0 - v / p) for p, v in zip(mass, z, strict=True) if p > 0)
    assert (
        abs(q0 * (1.0 - q0) - remaining - gain) < 1.0e-10 and 0.0 <= gain <= 0.25 + EPS
    )
    return float(gain)


def protect(scores, standard, info):
    allowed = [
        v if w >= info[standard] / 2 - EPS else -1.0
        for v, w in zip(scores, info, strict=True)
    ]
    choice = int(prefer(allowed, standard))
    assert allowed[choice] >= 0.0
    return choice


def acquire(first, n, coef, core, rule):
    fitting = rule is None
    arms = ("reference",) if fitting else ARMS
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
    reader = None if fitting else Reader([v[0] for v in records], coef)
    choices = {k: [None] * len(records) for k in arms}
    m = len(records)
    base = [[] for _ in bank]
    replacements = {key: {} for key in arms}
    decisions = {key: {} for key in arms}
    signals = [[] for _ in bank]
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
            if 2 <= t <= 16 and (fitting or any(i not in decisions[k] for k in arms)):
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
        live_ids = (
            [] if fitting else [i for i in range(m) if i not in decisions["memory"]]
        )
        if not fitting:
            here = reader.begin(partial, t, live_ids)
            where = {i: j for j, i in enumerate(live_ids)}
        if not todo:
            if not fitting:
                reader.finish(partial, t, core, replacements["memory"])
            continue
        raw6, q6, z6 = advance(live, partial, core, t, todo)
        previous, x = update(l, r, alpha, parts, partial, core, t, todo)
        if t < 2:
            if not fitting:
                reader.finish(partial, t, core, replacements["memory"])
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
            if not fitting and i in where:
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
            free = int(prefer(score6, standard))
            info = [trust(option[0][0], item[2]) for item in option[1]]
            best6 = protect(score6, standard, info)
            signals[i].append(opportunity_features(option))
            threshold = None
            chosen = {}
            if i not in decisions["reference"] and (t == 16 or max(score2) >= 0.0025):
                chosen["reference"] = standard
                if not fitting:
                    chosen["cell"] = best6
            if not fitting and i in where:
                threshold = rule.threshold(t, signals[i])
                if t == 16 or max(score6) >= threshold - EPS:
                    chosen.update(memory=best6, time=standard, free=free)
            paths[i].append([t, max(score2), score2, score6, threshold])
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
        if not fitting:
            reader.finish(partial, t, core, replacements["memory"])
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
    if fitting:
        assert all(len(x) == 15 for x in signals)
    else:
        for i in range(m):
            assert calls["free"][i][0] == calls["memory"][i][0]
            assert calls["time"][i][0] == calls["memory"][i][0]
            assert calls["cell"][i][0] == calls["reference"][i][0]
            assert len(signals[i]) == max(calls[k][i][0] for k in arms) - 1
    return combined, sealed, records, calls, signals, paths, choices, reader


def examples(first, n, coef, core, clock):
    groups, sealed, records, locked, signals, _, _, _ = acquire(
        first + 90000, n, coef, core, None
    )
    features = np.array(signals)
    assert features.shape == (8 * n, 15, 4)
    schedule = clock.fit(features)
    data, skip, calls = groups["reference"], groups["skip"], locked["reference"]
    parts = archive(records, coef)
    x = blocks.stream(data, core, parts)[0]
    basic = blocks.stream(skip, core, parts)[0]
    errors = []
    for i, (t, _, _, _, q, answer, _) in enumerate(calls):
        assert torch.equal(x[i, :t], basic[i, :t])
        errors.extend(
            [
                abs(float(x[i, t, 10]) - q),
                agree(mix(x, x[..., 10])[i, t], x.new_tensor(answer)),
            ]
        )
    assert max(errors) < 1.0e-10
    y = torch.eye(4, dtype=x.dtype)[targets(sealed, mix(x, x[..., 10]))]
    record = {
        "selected": [v[:3] for v in calls],
        "visits": counts(calls),
        "gap": max(errors),
        "observed": digest(x),
        "basic": digest(basic),
        "labels": digest(y),
    }
    return (x, basic, y, record), {
        "train": signals,
        "fit": schedule,
        "name": clock.name,
    }


def crossed(data, core, coef, public, calls, pred):
    init = prior(public, coef)
    seen = torch.arange(20)[None, :] == torch.tensor([v[0] for v in calls])[:, None]
    small, _, rows = compact(data, core, init, seen, Projection())
    dense, _, other = compact(data, core, init, seen, Projection(), True)
    assert rows == other and sum(rows) == len(calls) * 20 + 5 * sum(
        v[0] + 1 for v in calls
    )
    values = {
        "memory": small[0],
        "external": dense[0],
        "adjust": pred["adjust"],
        "adapter": pred["adapter"],
    }
    for p in values.values():
        rank(p)
    assert torch.max(abs(small[2] - dense[2])) < 1.0e-10
    after = small[2][seen]
    return {
        "checks": calls,
        "rows": rows,
        "after": after.tolist(),
        "gap": agree(small[0], dense[0]),
        "predictions": {k: v.tolist() for k, v in values.items()},
    }


@torch.no_grad()
def study(seeds, clock=None):
    design = Projection()
    if clock is None:
        clock = Protected()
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
    groups, sealed, records, locked, signals, paths, options, reader = acquire(
        first, n, coef, core, clock
    )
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
        if key in ("time", "cell", "free"):
            mixed[key] = crossed(data, core, coef, public, calls, pred)
            continue
        action = forward(
            data, core, coef, public, calls, design, pred, errors, options[key]
        )
        if key == "memory":
            online = torch.stack(reader.trace, 1)
            assert torch.equal(online, pred["memory"])
            pred["memory"] = online
        assert max(errors) < 1.0e-10
        frozen[key] = pred, calls, errors, action, x[..., 10].tolist()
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
        crossed=mixed,
        clock=certificate,
        signals=signals,
        paths=paths,
        online={"rows": reader.rows, "hashes": reader.states},
    )
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
