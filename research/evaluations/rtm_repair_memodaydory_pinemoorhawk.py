"""Ask once from live states. Save public likelihoods for post-hoc reachability."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_citrusbaytern as arena
import rtm_repair_memodaydory_rainvalleydove as previous_c
import torch
from rtm_repair_memodaydory_citrusbaytern import (
    a,
    agree,
    archive,
    at_check,
    blocks,
    error,
    front,
    join_mass,
    learned,
    mix,
    move,
    norm,
    rank,
    run,
    split,
    targets,
)
from rtm_repair_memodaydory_stonehilltern import (
    assess,
    disagreement,
    first_best,
    join,
    stack,
    visible,
)

SEEDS = range(362101001, 362101009)


def incoming(parts):
    pa, pb, odds = parts
    p = torch.cat((pa, pb))
    prior = p.new_tensor(blocks.base.MASS)[None, :, None, None]
    return p.sum(2)[:, None] * prior, norm(p, 2), odds.clone()


def update(l, r, alpha, parts, partial, core, t, indices):
    idx = torch.tensor(indices)
    both = torch.cat((idx, idx + len(alpha)))
    rows = idx.repeat(2)
    before = l[both].sum(1)[:, :, None, :] * r[both]
    prev = alpha[idx].sigmoid()
    left, right, z, ans = arena.step(partial, t, rows, core, l[both], r[both], False)
    l[both] = left
    r[both] = right
    za, zb = z.chunk(2)
    alpha[idx] = alpha[idx] + (za.log() - zb.log())
    q = alpha[idx].sigmoid()
    p0, p1 = ans.chunk(2)
    dist = (p0 - p1).abs().sum(1) * 0.5
    x = torch.cat(
        [p0, p1, torch.stack([parts[2][idx].sigmoid(), prev, q, za, zb, dist], 1)], 1
    )
    return split(before).numpy(), x


def sample(first, n, coef, core):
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
    m = len(records)
    base = [[] for _ in bank]
    replacements = {key: {} for key in policy.arms}
    decisions = {key: {} for key in policy.arms}
    flags = [[] for _ in bank]
    paths = [[] for _ in bank]
    replay = [[] for _ in bank]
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
            replay[i].append((menus, x[j].clone(), previous[j].copy()))
            chosen = {k: v for k, v in plan.items() if v is not None}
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
    for key in (*policy.arms, "skip"):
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
    calls = [decisions["memory"][i] for i in range(m)]
    assert sum(visits) == sum(2 * (v[0] + 1) for v in calls)
    # This independent replay is isolated from every call decision.
    x, tape = blocks.stream(combined["skip"], core, parts)
    gaps = []
    for i, steps in enumerate(replay):
        check = calls[i]
        assert len(steps) == check[0] - 1
        for t, (menus, public, prev) in enumerate(steps, 2):
            left, right, wt, _ = tape[t - 1]
            ix = [i, i + m]
            raw = left[ix].sum(1)[:, :, None, :] * right[ix]
            gaps.extend([error(x[i, t], public), error(raw, torch.from_numpy(prev))])
            row, mask, pack = base[i][t]
            scores = assess(
                raw.numpy(),
                float(wt[i]),
                mask,
                (row[3], pack[2]),
                menus,
                x[i, t].numpy(),
            )
            gains = [s[0] for s in scores]
            assert (max(gains) >= 0.0025 or t == 16) == (t == check[0])
            gaps.append(abs(max(gains) - paths[i][t - 2][1]))
            if t == check[0]:
                k = first_best(gains)
                assert k == check[1]
                gaps.append(abs(scores[k][3][check[2]] - check[4]))
    assert max(gaps) < 1.0e-10
    return (
        combined["memory"],
        combined["skip"],
        sealed,
        records,
        calls,
        flags,
        paths,
        visits,
        float(max(gaps)),
    )


def intervals(alpha):
    a0, a1 = alpha.unbind(1)
    total = a0 + a1

    def shifted(k):
        return total * a0 * k / (a0 * k + a1).clamp_min(1.0e-100)

    return shifted(np.exp(-1.0)), shifted(np.exp(1.0))


def response(m, alpha, u):
    amount = torch.stack([u, alpha.sum(1) - u], 1)
    return (amount[..., None] * m).sum((1, 2))


def affine(data, d, pred, errors):
    # Active actions are frozen. These atoms only evaluate the first observed suffix.
    mask = at_check(data[4], d, 1)
    table = at_check(data[5], d, 1)
    obs = at_check(data[3], d, 1)
    v = d["features"][:, 10]
    alpha = d["left"].sum(2).flatten(2) * torch.stack([v, 1 - v], 1)[:, :, None]
    basis = torch.eye(4, dtype=obs.dtype).reshape(1, 1, 4, 2, 1, 2)
    raw = (d["right"] * obs[:, None])[:, :, None] * basis
    m = blocks.base.answers(
        raw.flatten(0, 2), mask.repeat_interleave(8, 0), table.repeat_interleave(8, 0)
    ).reshape(len(v), 2, 4, 4)
    assert m.min() >= 0 and m.sum(-1).max() <= 1.0 + 1.0e-10
    for h, key in enumerate(("clean_only", "doubt_only")):
        joint = (m[:, h] * d["left"][:, h].sum(1).flatten(1)[..., None]).sum(1)
        errors.append(
            agree(joint / joint.sum(1, keepdim=True), at_check(pred[key], d, 1))
        )
    lo, hi = intervals(alpha)
    assert (lo >= 0).all() and (lo <= hi + 1.0e-12).all()
    for bits in product((0, 1), repeat=4):
        q = v.new_tensor(bits)[None]
        g = (2 * q - 1).expand(len(v), 4).reshape(-1, 2, 2)
        active, w = previous_c.conditional(d, v, g)
        left, right = join_mass(active, w, True)
        complete = blocks.base.answers(
            left.sum(1).unsqueeze(2) * right * obs, mask, table
        )
        via = response(m, alpha, lo + (hi - lo) * q)
        errors.append(error(complete, via))
        assert via.sum(1).min() > 0
    return {
        "alpha": alpha.tolist(),
        "joint": m.tolist(),
        "lo": lo.tolist(),
        "hi": hi.tolist(),
    }


@torch.no_grad()
def study(seeds, design=None):
    if design is None:
        design = previous_c.Design()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = learned.train(
        first, n, core, coef, learned.Design()
    )
    extra, record, training = design.fit(first, n, core, coef)
    data, skip, sealed, records, calls, flags, paths, visits, gap = sample(
        first, n, coef, core
    )
    when = [t[0] for t in calls]
    parts = archive(records, coef)
    errors = []
    (
        x,
        route,
        idx,
        _,
        _,
        _,
    ) = blocks.inspect_route(data, core, parts, params, errors)
    pred, _ = blocks.alternatives(data, core, parts, params, x, idx, avg, fixed, errors)
    pred["router"] = route
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=x.dtype), "memory", 1.0
    )
    d, main, info, signatures, rows, basic = previous_c.verify(
        data, skip, core, parts, when, design, extra, errors, x
    )
    pred.update(main)
    u, v = info["u"], info["v"]
    for i, (t, k, _, _, prob, answer, _) in enumerate(calls):
        errors.extend(
            [
                abs(float(v[i]) - prob),
                abs(float(u[i]) - flags[i][t - 2][1]),
                agree(x.new_tensor(answer), main["keep"][i, t]),
            ]
        )
    for name, w in (
        ("disabled", u),
        ("reverse", move(v, u)),
        ("hard", (v >= 0.5).to(v.dtype)),
        ("equal", v * 0 + 0.5),
    ):
        pred[name] = run(data, core, d, w)[0]
    pred["skip"] = mix(basic, basic[..., 10])
    pa, _pb, odds = parts
    uniform = torch.full_like(pa, 1.0 / pa[0].numel())
    neutral = front(data, core, (uniform, uniform, odds * 0), when)
    empty, half = design.apply(neutral, u * 0 + 0.5, extra["write"])
    pred["neutral"] = run(data, core, empty, half)[0]
    more, values = design.controls(data, core, d, u, extra, x)
    pred.update(more)
    info.update(values)
    fixed_parts = archive(records, coef, True)
    updated, _ = blocks.stream(data, core, fixed_parts)
    _fresh, changed, detail, restored, count, _ = previous_c.verify(
        data, skip, core, fixed_parts, when, design, extra, errors, updated
    )
    assert rows == count
    for name in ("memory", "keep", "matched", "collapse"):
        pred["repair_" + name] = changed[name]
    for tag, old, detail0, prior_hash in (
        (False, main["memory"], info, signatures),
        (True, changed["memory"], detail, restored),
    ):
        _d2, u2, w2, hist, again, _z, _, _ = previous_c.boundary(
            data, skip, core, archive(records, coef, tag), when, design, extra
        )
        assert torch.equal(w2, detail0["w"]) and torch.equal(u2, detail0["u"])
        assert torch.equal(again, old) and previous_c.hashes(hist) == prior_hash
    for out in pred.values():
        rank(out)
    law = affine(data, d, pred, errors)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, main["memory"])
    return {
        "search": visits,
        "stream_error": gap,
        "law": law,
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "checks": calls,
        "opportunities": paths,
        "flags": flags,
        "trust": x[..., 10].tolist(),
        "prior": odds.sigmoid().tolist(),
        "restored": updated[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "info": {k: v.tolist() for k, v in info.items()},
        "corrected": {k: v.tolist() for k, v in detail.items()},
        "rows": [2 * sum(t + 1 for t in when), rows],
        "states": [signatures, restored],
        "errors": errors,
        "fit": coef.tolist(),
        "training": journal,
        "training_extra": record,
        "training_info": training,
        "params": {k: v.tolist() for k, v in params.items()},
        "extra": {k: v.tolist() for k, v in extra.items()},
        "common": {k: v.tolist() for k, v in models.items()},
        "fixed": fixed,
        "block_train": training_error,
        "mean": avg.tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
