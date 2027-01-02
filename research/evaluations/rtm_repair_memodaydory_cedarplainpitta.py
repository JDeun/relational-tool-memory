"""Lock a verification question per policy before any answer is revealed."""

import json
from itertools import product

import numpy as np
import torch
from rtm_repair_memodaydory_hawthornbaykite import (
    EPS,
    MASK,
    MASS,
    Shared,
    a,
    agree,
    archive,
    arena,
    blocks,
    error,
    examples,
    flip,
    learned,
    mix,
    normalize,
    old,
    one,
    prior,
    rank,
    read,
    short_path,
    targets,
    train,
    training,
)
from rtm_repair_memodaydory_laurelbanktern import Projection, compact, verify
from rtm_repair_memodaydory_pinemoorhawk import (
    assess,
    disagreement,
    first_best,
    incoming,
    join,
    stack,
    update,
    visible,
)

SEEDS = range(376101001, 376101009)
ARMS = ("memory", "reference")


def init_live(public, coef):
    mass, p = prior(public, coef)
    p = p.flatten(0, 1)
    l = p.sum(2)[:, None] * p.new_tensor(arena.base.MASS)[None, :, None, None]
    return mass, l, arena.norm(p, 2)


def advance(live, data, core, t, todo):
    w, l, r = live
    i = torch.tensor(todo)
    ix = (6 * i[:, None] + torch.arange(6)).flatten()
    raw = l[ix].sum(1)[:, :, None, :] * r[ix]
    ll, rr, z, _ = arena.step(
        data, t, i.repeat_interleave(6), core, l[ix], r[ix], False
    )
    l[ix] = ll
    r[ix] = rr
    w[i] = normalize(w[i] * z.reshape(-1, 6))
    return raw.reshape(-1, 6, 2, 10, 2).numpy(), w[i].numpy(), z.reshape(-1, 6).numpy()


D = np.abs(MASK[:, None] - MASK[None, :]).sum(2) + MASK.sum(1)[:, None] / 8


def improvement(w):
    d = 2 * (w[1] + w[2:]) - 1.125 * w.sum()
    return float(max(0.0, d.max(), d.sum()))


def value(q, pair):
    # Each row is P(reply bit, hypothesis | basic evidence).
    assert (
        pair.shape == (2, 6)
        and pair.min() >= 0
        and np.max(abs(pair.sum(0) - q)) < 1.0e-10
    )
    assert abs(q.sum() - 1) < 1.0e-10
    v = sum(improvement(m) for m in pair) - improvement(q)
    loss = (D @ q).min()
    brute = loss - min(
        float(D[i] @ pair[0] + D[j] @ pair[1]) for i, j in product(range(6), repeat=2)
    )
    assert abs(brute - v) < 1.0e-10 and -EPS <= v <= loss + EPS
    return float(max(0.0, v))


class Risk:
    name = "risk"

    def score(self, q, pair, answers):
        return value(q, pair)


def proposal(policy, raw, q, z, mask, obs, menus):
    folded = raw[:, 0] + np.where(mask[None, :, None], raw[:, 1, :, ::-1], raw[:, 1])
    assert np.max(abs((folded * obs).sum((1, 2)) - z)) < 1.0e-10
    options = []
    for menu in menus:
        joint = np.stack([(folded * ev).reshape(6, 20) @ table for ev, table in menu])
        unconditional = joint * (q / z)[None, :, None]
        pair = unconditional.sum(-1)
        assert np.max(abs(pair.sum(0) - q)) < 1.0e-10
        score = policy.score(q, pair, unconditional)
        options.append(
            [float(score), value(q, pair), pair.tolist(), unconditional.sum(1).tolist()]
        )
    chosen = first_best([v[0] for v in options])
    return int(chosen), [q.tolist(), options]


def acquire(first, n, coef, core, rule):
    policy = arena.One()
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
    choices = [None] * len(records)
    m = len(records)
    base = [[] for _ in bank]
    replacements = {key: {} for key in ARMS}
    decisions = {key: {} for key in ARMS}
    flags = [[] for _ in bank]
    paths = [[] for _ in bank]
    l, r, alpha = incoming(parts)
    visits = []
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
            if 2 <= t <= 16 and i not in decisions["memory"]:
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
        todo = [i for i in range(m) if i not in decisions["memory"]]
        if not todo:
            continue
        assert t <= 16
        visits.append(2 * len(todo))
        raw6, q6, z6 = advance(live, partial, core, t, todo)
        previous, x = update(l, r, alpha, parts, partial, core, t, todo)
        if t < 2:
            continue
        locked = []
        for j, i in enumerate(todo):
            cells, menus = batch[i]
            row, mask0, pack = base[i][-1]
            public = x[j].numpy()
            scores = assess(
                previous[j], float(public[9]), mask0, (row[3], pack[2]), menus, public
            )
            flags[i].append([int(disagreement(public)), float(public[10])])
            plan = policy.choices(t, scores, public, {})
            paths[i].append(policy.log[-1])
            chosen = {k: v for k, v in plan.items() if v is not None}
            if chosen:
                act, choices[i] = proposal(
                    rule, raw6[j], q6[j], z6[j], mask0, row[3], menus
                )
                assert chosen["memory"] == first_best([v[0] for v in scores])
                chosen = {"memory": act, "reference": chosen["memory"]}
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
    assert all(len(d) == m for d in decisions.values())
    combined = {}
    sealed = []
    for key in (*ARMS, "skip"):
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
            if key == "memory":
                sealed.append((bank[i][2], s))
        combined[key] = join(rows)
    for u, v in zip(combined["skip"], partial, strict=True):
        if u is not None:
            assert torch.equal(u, v)
    calls = {k: [decisions[k][i] for i in range(m)] for k in ARMS}
    assert all(c is not None for c in choices)
    assert sum(visits) == sum(2 * (v[0] + 1) for v in calls["memory"])
    assert all(x[0] == y[0] for x, y in zip(*calls.values(), strict=True))
    return combined, sealed, records, calls, flags, paths, visits, choices


def forward(data, core, coef, public, calls, rule, pred, errors, options):
    # Strip hidden damage indicators and allow only the current event flag into the state machine.

    when = torch.tensor([c[0] for c in calls])
    idx = torch.arange(len(when))
    seen = torch.arange(20)[None, :] == when[:, None]
    assert torch.equal(data[3][~seen], data[7][~seen])
    init = prior(public, coef, True)
    trace, hashes, rows, panel, joint, basic, external, loss = verify(
        data, core, init, seen, rule, errors
    )
    pred["memory"] = trace[0]
    pred["external"] = external
    before, after, selected = (v[idx, when] for v in trace[1:])
    controls = rule.controls(before, after)
    controls["output_only"] = selected
    for key, q in controls.items():
        pred[key] = read(when, trace[0], panel, joint, q)
    pre = Projection(True)
    pred["pre"] = compact(data, core, init, seen, pre)[0][0]
    errors.append(agree(pred["pre"], compact(data, core, init, seen, pre, True)[0][0]))
    for i, j in (("memory", "disabled"), ("pre", "six_pre")):
        errors.append(agree(pred[i][idx, when + 1], pred[j][idx, when + 1]))
    errors.append(agree(pred["disabled"], pred["output_only"]))
    # Rebuild the entire six-way mixture independently of the branch pruning.
    paths = old.compact(data, core, init[0][:, None], init[1][:, None])
    errors.append(agree(pred["disabled"], paths[0][:, 0]))
    blank = (
        init[0].new_tensor(MASS).expand_as(init[0]),
        torch.full_like(init[1], 1 / 40),
    )
    pred["unlinked"] = compact(data, core, blank, seen, rule)[0][0]
    for v in pred.values():
        rank(v)
    for j, ((q, menu), (_, k, bit, *_)) in enumerate(zip(options, calls, strict=True)):
        chosen = menu[k]
        w = before.new_tensor(chosen[2][bit])
        out = before.new_tensor(chosen[3][bit])
        errors.extend(
            [
                error(before[j], before.new_tensor(q)),
                error(after[j], w / w.sum()),
                error(trace[0][j, when[j]], out / out.sum()),
            ]
        )

    def diagnose(records):
        # No hidden record labels are used until the preceding predictions have been fixed.
        true = torch.tensor(
            [list(MASK.tolist()).index(list(map(int, r[1]))) for r in records]
        )
        pred["oracle"] = read(when, trace[0], panel, joint, one(true, after))
        corrected = [flip(r[0], r[1]) for r in records]
        updated = prior(corrected, coef)
        repaired, rhash, _, _, _, _, _, _ = verify(
            data, core, updated, seen, rule, errors
        )
        pred["repair_memory"] = repaired[0]
        for source, ref, h in ((public, trace, hashes), (corrected, repaired, rhash)):
            again, restore, _ = compact(data, core, prior(source, coef), seen, rule)
            assert h == restore and all(
                torch.equal(a, b) for a, b in zip(again, ref, strict=True)
            )
        detail = {
            "projection": loss,
            "initial": init[0].tolist(),
            "joint": joint.tolist(),
            "basic": basic.tolist(),
            "panel": panel.tolist(),
            "rows": rows,
            "picked": selected.tolist(),
            "before": before.tolist(),
            "after": after.tolist(),
            "truth": true.tolist(),
            "corrected": repaired[3][idx, when].tolist(),
        }
        return detail, [hashes, rhash]

    return diagnose


@torch.no_grad()
def study(seeds, question=None):
    design = Projection()
    if question is None:
        question = Risk()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    batch = examples(first, n, coef, core)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), batch
    )
    extra, diary, witness = training(batch)
    groups, sealed, records, locked, flags, paths, visits, options = acquire(
        first, n, coef, core, question
    )
    parts = archive(records, coef)
    skip = groups["skip"]
    frozen = {}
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

        action = forward(
            data,
            core,
            coef,
            [r[0] for r in records],
            calls,
            design,
            pred,
            errors,
            options,
        )
        assert max(errors) < 1.0e-10
        frozen[key] = pred, calls, errors, action, x[..., 10].tolist()
    result = {}
    for key, (pred, calls, errors, action, trust) in frozen.items():
        details, states = action(records)
        for value in pred.values():
            rank(value)
        assert max(errors) < 1.0e-10
        result[key] = details, states
    gold = targets(sealed, frozen["memory"][0]["memory"])
    reports = {}
    for key, (pred, calls, errors, _, trust) in frozen.items():
        details, states = result[key]
        reports[key] = {
            "search": visits,
            "stream_error": max(errors),
            "gold": gold.tolist(),
            "predictions": {k: v.tolist() for k, v in pred.items()},
            "checks": calls,
            "opportunities": paths,
            "flags": flags,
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
    z["options"] = options
    z["question"] = question.name
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
