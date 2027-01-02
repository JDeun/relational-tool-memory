"""Spend one real check on separating clean and damaged experience."""

import json
from itertools import product

import numpy as np
import rtm_repair_memodaydory_maplebrooktern as blocks
import rtm_repair_memodaydory_peachbayowl as learned
import torch
from rtm_repair_memodaydory_fircrestauk import (
    a,
    agree,
    archive,
    b,
    error,
    rank,
    targets,
    visible,
)
from rtm_repair_memodaydory_flowervalleykite import evaluate

SEEDS = range(358101001, 358101009)
EPS = 1.0e-12


def first_best(scores):
    return next(i for i, v in enumerate(scores) if v >= max(scores) - EPS)


def question_value(q, yes, z):
    # yes is joint P(H=0,b); z is P(b), conditional on the basic observation.
    after = np.divide(yes, z, out=np.full_like(z, q), where=z > 0)
    gain = float(z @ ((after - q) ** 2))
    cross = float((yes[1] - q * z[1]) ** 2 / (z[0] * z[1])) if min(z) > 0 else 0.0
    assert abs(gain - cross) < 1.0e-10 and -EPS <= gain <= q * (1 - q) + 1.0e-10
    return after, gain


def assess(previous, w, mask, regular, menus, x):
    # A second evaluation sums the two branches directly in folded coordinates.
    table = evaluate((previous[:, None], w), mask, regular, menus)
    folded = previous[:, 0] + np.where(
        mask[None, :, None], previous[:, 1, :, ::-1], previous[:, 1]
    )
    obs, public = regular
    z = (folded * obs).sum((1, 2))
    assert min(z) > 0 and np.max(np.abs(z - x[11:13])) < 1e-10
    q = float(x[10])
    assert abs(table["base"] - q) < 1.0e-10
    raw = (folded * obs).reshape(2, 20) @ public / z[:, None]
    assert np.max(abs(raw.reshape(-1) - x[:8])) < 1.0e-10
    full = q * raw[0] + (1.0 - q) * raw[1]
    cond = folded * np.array([q, 1.0 - q])[:, None, None] / z[:, None, None]
    scores = []
    for menu, other in zip(menus, table["menus"], strict=True):
        pair = np.stack([(cond * ev).reshape(2, 20) @ ans for ev, ans in menu])
        # reply x hypothesis x answer
        joint = pair.sum(1)
        assert np.max(abs(joint.sum(0) - full)) < 1.0e-10
        assert np.max(abs(pair.sum(0) - np.array([q, 1 - q])[:, None] * raw)) < 1.0e-10
        mass = joint.sum(1)
        after, gain = question_value(q, pair[:, 0].sum(1), mass)
        value = float(joint.max(1).sum() - full.max())
        best = max(
            float(joint[0, i] + joint[1, j]) for i, j in product(range(4), repeat=2)
        )
        assert abs(best - full.max() - value) < 1.0e-10
        assert abs(gain - other[0]) < 1.0e-10 and abs(best - other[1]) < 1.0e-10
        assert abs(mass @ after - q) < 1.0e-10 and value >= -1.0e-10
        scores.append((gain, max(0.0, value), mass, after, joint))
    return scores


def disagreement(row):
    best = lambda v: first_best(v)
    return best(row[:4]) != best(row[4:8])


class Policy:
    arms = ("memory", "answer", "early", "fixed", "fixed_answer")

    def choices(self, t, scores, row, params):
        cause = first_best([v[0] for v in scores])
        answer = first_best([v[1] for v in scores])
        trigger = disagreement(row) and 0.2 <= row[10] <= 0.8
        return {
            "memory": cause if trigger or t == 16 else None,
            "answer": answer if trigger or t == 16 else None,
            "early": cause if t == 2 else None,
            "fixed": cause if t == 9 else None,
            "fixed_answer": answer if t == 9 else None,
        }


def join(rows):
    return [
        None if col[0] is None else torch.cat(col) for col in zip(*rows, strict=True)
    ]


def stack(obs):
    return torch.from_numpy(np.stack(obs))


def acquire(first, n, coef, core, params, policy):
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
    evidence = []
    masks = []
    maps = []
    signs = stack(
        [np.array([2 * int(v[2]) - 1 for v in ar], dtype=float) for ar, _, _ in records]
    )
    moments = [a.moments(p) for p in initial]
    p0 = stack(initial)
    for t in range(20):
        batch = []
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
            if 2 <= t <= 16:
                bit = row[7][1]
                batch.append(
                    a.panels(
                        board,
                        scout,
                        masked,
                        *pre[:2],
                        2,
                        bit,
                        pre[2][:, 2, bit],
                        pre[4],
                    )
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
        if not 2 <= t <= 16:
            continue
        # Remaining policies have exactly the basic prefix, never an earlier check.
        x, tape = blocks.stream(partial, core, parts, t + 1)
        left, right, wt, _ = tape[t - 1]
        joint = left.sum(1)[:, :, None, :] * right
        previous = torch.stack(joint.chunk(2), 1).numpy()
        locked = []
        for i, (cells, menus) in enumerate(batch):
            row, mask0, pack = base[i][-1]
            public = x[i, -1].numpy()
            scores = assess(
                previous[i], float(wt[i]), mask0, (row[3], pack[2]), menus, public
            )
            flags[i].append([int(disagreement(public)), float(public[10])])
            plan = policy.choices(t, scores, public, params)
            assert set(plan) == set(policy.arms)
            chosen = {
                k: v for k, v in plan.items() if v is not None and i not in decisions[k]
            }
            locked.append((chosen, scores))
        for i, (chosen, scores) in enumerate(locked):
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
    choices = {k: [rows[i] for i in range(m)] for k, rows in decisions.items()}
    return combined, sealed, records, choices, flags


def shared_readers(data, core, x, params, avg, fixed, errors):
    net = params["blocks"]
    w = params["memory"]
    idx = blocks.choose(x, w)
    y, n = blocks.dispatch(x, net, idx)
    out, j, m = blocks.external(x, net, w)
    assert torch.equal(idx, j) and n == m
    errors.append(agree(y, out))
    blind = blocks.choose(blocks.masked(x, avg), params["blind"])
    left = blocks.expert(x, net, 0)
    right = blocks.expert(x, net, 1)
    errors.append(agree(y, torch.where(idx[..., None] == 0, left, right)))
    pred = {
        "memory": y,
        "external": out,
        "adjust": b.forward(data, core, "full", 0),
        "direct": blocks.mix(x, blocks.gate(x, params["direct"]).sigmoid()),
        "weighted": blocks.mix(x, x[..., 10]),
        "blind": blocks.dispatch(x, net, blind)[0],
        "adapter": blocks.expert(
            x, net, fixed, blocks.residual(x, params["adapter"]), "adapter"
        ),
        "output": blocks.expert(
            x, net, fixed, blocks.residual(x, params["output"]), "output"
        ),
        "both": blocks.mix(
            torch.cat([left, right], -1), blocks.gate(x, params["both"]).sigmoid()
        ),
    }
    for v in pred.values():
        rank(v)
    gap = rank(left) != rank(right)
    return pred, idx, gap


def comparisons(groups, choices, core, parts, params, avg, fixed, errors):
    before, _ = blocks.stream(groups["skip"], core, parts)
    skip, baseidx, gap = shared_readers(
        groups["skip"], core, before, params, avg, fixed, errors
    )
    readings = {"skip": skip}
    routes = {"skip": baseidx}
    trust = {"skip": before[..., 10]}
    for tag, decisions in choices.items():
        data = groups[tag]
        x, _ = blocks.stream(data, core, parts)
        out, idx, _ = shared_readers(data, core, x, params, avg, fixed, errors)
        held = blocks.dispatch(x, params["blocks"], baseidx)[0]
        only = blocks.dispatch(before, params["blocks"], idx)[0]
        out.update(held=held, choice=only)
        for i, (t, _, _, _, q, probs, _) in enumerate(decisions):
            errors.extend(
                [
                    error(x[i, :t], before[i, :t]),
                    abs(float(x[i, t, 10]) - q),
                    agree(out["weighted"][i, t], x.new_tensor(probs)),
                ]
            )
            assert torch.equal(idx[i, :t], baseidx[i, :t])
            for name in skip:
                errors.append(agree(out[name][i, :t], skip[name][i, :t]))
        readings[tag] = out
        routes[tag] = idx
        trust[tag] = x[..., 10]
    return readings, routes, trust, gap


@torch.no_grad()
def study(seeds, policy=None):
    if policy is None:
        policy = Policy()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error = learned.train(
        first, n, core, coef, learned.Design()
    )
    groups, sealed, records, choices, flags = acquire(
        first, n, coef, core, params, policy
    )
    parts = archive(records, coef)
    errors = []
    data = groups["memory"]
    x, y, idx, ext, hashes, counts = blocks.inspect_route(
        data, core, parts, params, errors
    )
    pred, paths = blocks.alternatives(
        data, core, parts, params, x, idx, avg, fixed, errors
    )
    paths["previous"] = blocks.choose(x, params["previous"])
    pred["previous"] = blocks.dispatch(x, params["blocks"], paths["previous"])[0]
    pred.update(memory=y, external=ext)
    paths["memory"] = idx
    for k, (name, mode, ratio) in a.PATHS.items():
        pred["legacy_" + k] = a.r.forward(
            data, core, torch.from_numpy(models[name]), mode, ratio
        )
    pred["calibrated"] = a.r.forward(
        data, models["calibrated"], torch.zeros(80, dtype=y.dtype), "memory", 1.0
    )
    readings, assigned, probabilities, gap = comparisons(
        groups, choices, core, parts, params, avg, fixed, errors
    )
    for key, v in readings["memory"].items():
        if key in pred:
            errors.append(agree(pred[key], v))
    assert torch.equal(assigned["memory"], idx)
    corrected = archive(records, coef, True)
    fresh, repair, choice, _, fixed_hashes, _ = blocks.inspect_route(
        data, core, corrected, params, errors
    )
    paths["repair"] = choice
    pred["repair"] = repair
    pred["repair_direct"] = blocks.mix(fresh, fresh[..., 10])
    pred["repair_held"] = blocks.dispatch(fresh, params["blocks"], idx)[0]
    pred["repair_choice"] = blocks.dispatch(x, params["blocks"], choice)[0]
    for tag, old, seen, route, signatures in (
        (False, y, x, idx, hashes),
        (True, repair, fresh, choice, fixed_hashes),
    ):
        again, tape = blocks.stream(data, core, archive(records, coef, tag))
        key = blocks.choose(again, params["memory"])
        assert torch.equal(key, route) and torch.equal(seen, again)
        assert torch.equal(blocks.dispatch(again, params["blocks"], key)[0], old)
        assert signatures == [b.fingerprint(list(v)) for v in tape]
    for v in pred.values():
        rank(v)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, y)
    trials = {}
    for tag, row in readings.items():
        trials[tag] = {
            "pred": {k: v.tolist() for k, v in row.items()},
            "route": assigned[tag].tolist(),
            "trust": probabilities[tag].tolist(),
        }
    return {
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "routes": {k: v.tolist() for k, v in paths.items()},
        "counts": counts,
        "fixed": fixed,
        "block_train": training_error,
        "trials": trials,
        "checks": choices,
        "flags": flags,
        "gap": gap.tolist(),
        "mean": avg.tolist(),
        "errors": errors,
        "states": [hashes, fixed_hashes],
        "fit": coef.tolist(),
        "trust": x[..., 10].tolist(),
        "prior": parts[2].sigmoid().tolist(),
        "restored": fresh[..., 10].tolist(),
        "damage": [sum(bits) for _, bits, _ in records],
        "mass": [z for _, _, z in records],
        "training": journal,
        "params": {k: v.tolist() for k, v in params.items()},
        "common": {k: v.tolist() for k, v in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
