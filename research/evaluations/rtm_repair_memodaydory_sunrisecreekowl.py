"""Store the evidence supplied by the extra call, separately from ordinary updates."""

import json

import rtm_repair_memodaydory_birchbaydove as schedule
import torch
from rtm_repair_memodaydory_maplebrooktern import (
    cost,
    expert,
    fit,
    gate,
    init,
    masked,
    mix,
    residual,
    train_data,
)
from rtm_repair_memodaydory_stonehilltern import (
    a,
    acquire,
    agree,
    archive,
    b,
    blocks,
    error,
    learned,
    rank,
    shared_readers,
    targets,
)

SEEDS = range(358501001, 358501009)


class TrainCall(schedule.Policy):
    arms = ("memory",)

    def choices(self, *args):
        return {"memory": super().choices(*args)["memory"]}


def record(x, ordinary, when, sign=1, reference=False):
    # Only update on the designated observation. Never apply the factor to q_t twice.
    horizon = x.shape[1]
    out = x.clone()
    for i, t in enumerate(when):
        if t >= horizon:
            continue
        q = ordinary[i, t, 10].clamp(1.0e-12, 1 - 1.0e-12)
        v = x[i, t, 10].clamp(1.0e-12, 1 - 1.0e-12)
        p = x[i, t, 8].clamp(1.0e-12, 1 - 1.0e-12)
        if reference:
            yes = p * v * (1 - q)
            no = (1.0 - p) * (1.0 - v) * q
            value = yes / (yes + no)
        else:
            value = (p.logit() + sign * (v.logit() - q.logit())).sigmoid()
        out[i, t:, 8] = value
    return out


def locked_training(first, n, core, coef):
    groups, sealed, records, actions, _ = acquire(first, n, coef, core, {}, TrainCall())
    parts = archive(records, coef)
    no, _ = blocks.stream(groups["skip"], core, parts)
    x, _ = blocks.stream(groups["memory"], core, parts)
    when = [row[0] for row in actions["memory"]]
    data = record(x, no, when)
    y = torch.eye(4, dtype=x.dtype)[targets(sealed, mix(x, x[..., 10]))]
    return data, y, x, no, when


def train(first, n, core, coef, design):
    a0, y0 = train_data(first + 80000, n, core, coef)
    params = {}
    stats = {}

    def learn(k, length, fn):
        params[k], stats[k] = fit(init(length), fn)
        return params[k]

    net = learn(
        "blocks",
        80,
        lambda v: 0.5 * sum(cost(expert(a0, v, h), y0).mean() for h in (0, 1)),
    )
    x, y, plain, basic, when = locked_training(first + 90000, n, core, coef)
    avg = x[..., 8:13].mean((0, 1))
    blind = masked(x, avg)
    l, r = expert(x, net, 0), expert(x, net, 1)
    fixed = int(cost(r, y).mean() < cost(l, y).mean() - 1.0e-12)
    learn("memory", 60, lambda w: design.loss(gate(x, w), x, y, l, r))
    learn("blind", 60, lambda w: design.loss(gate(blind, w), x, y, l, r))
    learn("no_write", 60, lambda w: design.loss(gate(plain, w), plain, y, l, r))
    u, v = expert(basic, net, 0), expert(basic, net, 1)
    learn("old_policy", 60, lambda w: design.loss(gate(basic, w), basic, y, u, v))
    learn("previous", 60, lambda w: blocks.Design().loss(gate(x, w), x, y, l, r))
    learn("direct", 60, lambda w: cost(mix(x, gate(x, w).sigmoid()), y).mean())
    learn(
        "both",
        60,
        lambda w: cost(mix(torch.cat((l, r), -1), gate(x, w).sigmoid()), y).mean(),
    )
    for kind in ("adapter", "output"):
        learn(
            kind,
            60,
            lambda w, k=kind: cost(expert(x, net, fixed, residual(x, w), k), y).mean(),
        )
    return params, stats, avg, fixed, [float(cost(z, y).mean()) for z in (l, r)], when


def replay(data, skip, core, parts, when, params, errors):
    plain, _, _, _, hashes, _ = blocks.inspect_route(data, core, parts, params, errors)
    no, _, _, _, base_hashes, _ = blocks.inspect_route(
        skip, core, parts, params, errors
    )
    x = record(plain, no, when)
    separate = record(plain, no, when, reference=True)
    errors.append(error(x, separate))
    w = params["memory"]
    idx = blocks.choose(x, w)
    y, counts = blocks.dispatch(x, params["blocks"], idx)
    ext, other, costs = blocks.external(separate, params["blocks"], w)
    assert costs == counts and torch.equal(idx, other)
    errors.append(agree(y, ext))
    for t in range(1, 21):
        short = record(plain[:, :t], no[:, :t], when)
        assert torch.equal(x[:, :t], short)
        assert torch.equal(blocks.choose(short, w), idx[:, :t])
    return (
        x,
        y,
        idx,
        ext,
        (hashes, base_hashes, blocks.b.fingerprint([x[..., 8]])),
        counts,
        plain,
        no,
    )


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
        when = [d[0] for d in decisions]
        ordinary = x
        x = record(ordinary, before, when)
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
        policy = schedule.Policy()
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    params, journal, avg, fixed, training_error, training_when = train(
        first, n, core, coef, learned.Design()
    )
    groups, sealed, records, choices, flags = acquire(
        first, n, coef, core, params, policy
    )
    parts = archive(records, coef)
    errors = []
    data = groups["memory"]
    when = [r[0] for r in choices["memory"]]
    x, y, idx, ext, hashes, counts, plain, no = replay(
        data, groups["skip"], core, parts, when, params, errors
    )
    reverse = record(plain, no, when, sign=-1)
    pred, paths = blocks.alternatives(
        data, core, parts, params, x, idx, avg, fixed, errors
    )
    paths["previous"] = blocks.choose(x, params["previous"])
    pred["previous"] = blocks.dispatch(x, params["blocks"], paths["previous"])[0]
    for k, inputs, weights in (
        ("no_write", plain, "no_write"),
        ("old_policy", plain, "old_policy"),
        ("disabled", plain, "memory"),
        ("reverse", reverse, "memory"),
    ):
        paths[k] = blocks.choose(inputs, params[weights])
        pred[k] = blocks.dispatch(x, params["blocks"], paths[k])[0]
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
    fresh, repair, choice, _, fixed_hashes, _, _, _ = replay(
        data, groups["skip"], core, corrected, when, params, errors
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
        source = archive(records, coef, tag)
        plain2, tape = blocks.stream(data, core, source)
        basic2, unchecked = blocks.stream(groups["skip"], core, source)
        again = record(plain2, basic2, when)
        key = blocks.choose(again, params["memory"])
        assert torch.equal(key, route) and torch.equal(seen, again)
        assert torch.equal(blocks.dispatch(again, params["blocks"], key)[0], old)
        assert signatures == (
            [b.fingerprint(list(v)) for v in tape],
            [b.fingerprint(list(v)) for v in unchecked],
            b.fingerprint([again[..., 8]]),
        )
    for v in pred.values():
        rank(v)
    assert max(errors) < 1.0e-10
    gold = targets(sealed, y)
    trials = {}
    opportunities = [policy.log[i :: len(records)] for i in range(len(records))]
    for i, steps in enumerate(opportunities):
        assert [v[0] for v in steps] == list(range(2, 17))
        assert when[i] == next((r[0] for r in steps if r[1] >= 0.0025), 16)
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
        "opportunities": opportunities,
        "train_when": training_when,
        "written": x[..., 8].tolist(),
        "reverse": reverse[..., 8].tolist(),
        "written_fixed": fresh[..., 8].tolist(),
        "trials": trials,
        "checks": choices,
        "flags": flags,
        "gap": gap.tolist(),
        "mean": avg.tolist(),
        "errors": errors,
        "states": [hashes[0], fixed_hashes[0]],
        "record_states": [hashes, fixed_hashes],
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
