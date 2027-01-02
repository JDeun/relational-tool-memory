"""Choose a question directly from the same states that advance after its answer."""

import json
from itertools import product

import numpy as np
import torch
from rtm_repair_memodaydory_cedarplainpitta import (
    ARMS,
    EPS,
    Projection,
    Shared,
    a,
    advance,
    agree,
    archive,
    arena,
    assess,
    blocks,
    disagreement,
    examples,
    first_best,
    forward,
    incoming,
    init_live,
    join,
    learned,
    mix,
    normalize,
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
from rtm_repair_memodaydory_hawthornbaykite import fingerprint
from rtm_repair_memodaydory_laurelbanktern import project_mixture

SEEDS = range(376501001, 376501009)


class Answer:
    name = "answer"

    def score(self, q, pair, answers):
        joint = answers.sum(1)
        assert joint.shape == (2, 4) and abs(joint.sum() - 1) < 1.0e-10
        best = joint.max(1).sum()
        brute = max(joint[0, i] + joint[1, j] for i, j in product(range(4), repeat=2))
        gain = best - joint.sum(0).max()
        assert abs(brute - best) < EPS and gain >= -EPS
        return float(max(gain, 0.0))


def prefer(scores, current):
    return current if scores[current] >= max(scores) - EPS else first_best(scores)


class Reader:
    def __init__(self, public, coef):
        self.mass, self.l, self.r = init_live(public, coef)
        self.trace = []
        self.rows = []
        self.states = []

    def begin(self, data, t, todo):
        m = self.mass
        ix, h = (m > 0).nonzero(as_tuple=True)
        self.rows.append(len(ix))
        basic = arena.state.compact_step(self.l, self.r, data[7][ix, t])[2]
        base = torch.zeros_like(m)
        base[ix, h] = m[ix, h] * basic
        before = normalize(base)
        self.pending = (ix, h, basic, before)
        if not todo:
            return None
        ids = torch.tensor(todo)
        sel = m[ix, 1] > 0
        assert torch.equal(ix[sel], ids.repeat_interleave(6))
        raw = self.l[sel].sum(1)[:, :, None, :] * self.r[sel]
        return (
            raw.reshape(-1, 6, 2, 10, 2).numpy(),
            before[ids].numpy(),
            basic[sel].reshape(-1, 6).numpy(),
        )

    def finish(self, data, t, core, replacements):
        ix, h, basic, before = self.pending
        confirmed = torch.zeros(len(before), dtype=torch.bool)
        # Only this policy's actual answer enters the current observation.
        for k, (time, (row, mask, packet)) in replacements.items():
            if t != time:
                continue
            confirmed[k] = True
            d = stack([row[3]])[0]
            same = stack([mask])[0].bool()
            data[3][k, t] = torch.stack(
                [d, torch.where(same[..., None], d.flip(-1), d)]
            )
            data[5][k, t] = stack([packet[2]])[0]
        l, r, joint, ans = arena.step(data, t, ix, core, self.l, self.r, False)
        weight = torch.zeros_like(before)
        weight[ix, h] = before[ix, h] * (joint / basic)
        w = normalize(weight)
        panel = ans.new_zeros(len(w), 6, 4)
        panel[ix, h] = ans
        answer = (panel * w[..., None]).sum(1)
        if confirmed.any():
            take = confirmed[ix]
            u, v = project_mixture(
                w[confirmed],
                l[take].unflatten(0, (-1, 6)),
                r[take].unflatten(0, (-1, 6)),
            )
            idx = take & (h == 0)
            l[idx], r[idx] = u, v
            w[confirmed] = 0.0
            w[confirmed, 0] = 1.0
        keep = w[ix, h] > 0
        self.mass, self.l, self.r = w, l[keep], r[keep]
        self.trace.append(answer)
        self.states.append(fingerprint(self.l, self.r, w, w > 0, answer))
        self.pending = None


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
    reader = Reader([v[0] for v in records], coef)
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
        current = reader.begin(partial, t, todo)
        if not todo:
            reader.finish(partial, t, core, replacements["memory"])
            continue
        assert t <= 16
        visits.append(2 * len(todo))
        raw6, q6, z6 = current
        # Independent acquisition for the replay control, never used by the reader.
        replay = advance(live, partial, core, t, todo)
        assert all(
            np.max(abs(x - y)) < 1.0e-10 for x, y in zip(current, replay, strict=True)
        )
        previous, x = update(l, r, alpha, parts, partial, core, t, todo)
        if t < 2:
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
            flags[i].append([int(disagreement(public)), float(public[10])])
            plan = policy.choices(t, scores, public, {})
            paths[i].append(policy.log[-1])
            chosen = {k: v for k, v in plan.items() if v is not None}
            if chosen:
                act, choices[i] = proposal(
                    rule, raw6[j], q6[j], z6[j], mask0, row[3], menus
                )
                assert chosen["memory"] == first_best([v[0] for v in scores])
                ref = chosen["memory"]
                act = prefer([v[0] for v in choices[i][1]], ref)
                _, other = proposal(rule, *(v[j] for v in replay), mask0, row[3], menus)
                assert act == prefer([v[0] for v in other[1]], ref)
                chosen = {"memory": act, "reference": ref}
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
        reader.finish(partial, t, core, replacements["memory"])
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
    return combined, sealed, records, calls, flags, paths, visits, choices, reader


@torch.no_grad()
def study(seeds, question=None):
    design = Projection()
    if question is None:
        question = Answer()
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
    groups, sealed, records, locked, flags, paths, visits, options, reader = acquire(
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
        if key == "memory":
            online = torch.stack(reader.trace, 1)
            errors.append(agree(online, pred["memory"]))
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
    assert reader.states == z["states"][0] and reader.rows == z["details"]["rows"]
    saved = 3 * sum(visits)
    assert sum(reader.rows) == len(records) * 20 + 5 * sum(
        t + 1 for t, *_ in z["checks"]
    )
    z["online"] = {"rows": reader.rows, "hashes": reader.states, "removed": saved}
    z["question"] = question.name
    return z


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
