"""Learn which transitions to revise from the evidence for each destination."""

import json

import numpy as np
import rtm_repair_memodaydory_bluewillowskylark as prev
import rtm_repair_memodaydory_copperelmwren as training_source
import torch
from rtm_repair_memodaydory_bluewillowskylark import (
    G,
    S,
    b,
    bit473,
    close,
    fingerprint,
    prior469,
    project,
    tick,
)
from rtm_repair_memodaydory_maplebrooktern import cost, fit, init
from rtm_repair_memodaydory_meadowashlark import (
    Conditional,
    Projection,
    Shared,
    a,
    acquire,
    agree,
    archive,
    base,
    blocks,
    counts,
    forward,
    learned,
    mix,
    old,
    rank,
    research467,
    research468,
    research469,
    revise,
    targets,
    train,
    training,
)

SEEDS = range(442301001, 442301009)
DEST = torch.tensor([[i, G[i], S[i], S[G[i]]] for i in range(10)])
SOURCES = DEST.argsort(0)
EYE = torch.nn.functional.one_hot(DEST, num_classes=10).double()
OPERATORS = ("frozen", "reverse", "recent", "permuted")


def decode473(w, role):
    assert w.shape == (60,)
    q = (2 * w[:30]).tanh().view(10, 3)
    k = (2 * w[30:42]).tanh().view(4, 3)
    if role == "permuted":
        q = q.roll(1, 0)
    m = w[42:51].tanh().view(3, 3)
    prior = w.new_tensor([0.90, 0.04, 0.04, 0.02]).log() + w[51:55]
    eta = 4 * w[55].sigmoid()
    hold = (2 + w[56]).sigmoid()
    return q, k, m, prior, eta, hold, w[57:]


def wire473(records, coef):
    weights, states = prior469(records, coef)
    return project((states * weights[:, :, None, None, None]).sum(1))


def bit_rate473(before, post, sign, coef, bias):
    prev = before.sum((1, 3))
    now = post.sum((1, 3))
    x = torch.stack(
        [
            torch.ones_like(sign[:, 0]),
            now.square().sum(1),
            (now - prev).abs().sum(1),
            sign[:, 0] * sign[:, 1],
        ],
        1,
    )
    return (
        x @ coef[:, 2] + x[:, [0, 1, 3]] @ bias + x.new_tensor(b.phase.m.LOGIT[2])
    ).sigmoid()


def edge473(x, kernel, obs):
    # Aggregate at each destination. Score all four physical routes separately.
    g = x.new_zeros(len(x), 10, 4)
    parts = []
    for e in range(4):
        moved = x * kernel[:, None, :, e, None]
        g[:, :, e] = (moved * obs[:, :, DEST[:, e], :]).sum((1, 3))
        parts.append(moved[:, :, SOURCES[:, e], :])
    before = sum(parts)
    mass = before * obs
    z = mass.flatten(1).sum(1)
    return before, mass / z[:, None, None, None], g / z[:, None, None], z


def dense473(x, kernel, obs):
    # Explicit route x destination table, including coincident destinations.
    split = kernel[:, :, :, None] * EYE
    joint = x[:, :, :, None, None, :] * split[:, None, :, :, :, None]
    before = joint.sum((2, 3))
    after = joint * obs[:, :, None, None, :, :]
    z = after.flatten(1).sum(1)
    return (
        before,
        after.sum((2, 3)) / z[:, None, None, None],
        after.sum((1, 4, 5)) / z[:, None, None],
        z,
    )


def update473(table, xi, q, k, dense):
    if dense:
        diff = xi.sum(2, keepdim=True) * table
        return torch.einsum("bie,ij,ek->bjk", xi - diff, q, k)
    delta = xi - xi.sum(2, keepdim=True) * table
    return (q.T @ delta) @ k


def kernel473(q, k, m, prior):
    return ((q @ m) @ k.T + prior).softmax(-1)


def path_b473(
    data, x0, coef, w, role="online", dense=False, size=20, record=False, patch=None
):
    q, k, origin, base_rate, eta, hold, bias = decode473(w, role)
    mem = origin.expand(len(x0), 3, 3)
    idx = torch.arange(len(x0))
    preds, tags, logs, states = [], [], [], []
    post = rate = None
    for t in range(size):
        sign, mask, tab, obs = tick(data, idx, t)
        if patch is not None:
            # Take one step using the live relation, but do not carry that
            # output posterior into the next prediction.
            mem = patch[0][t][0]
            if t:
                post, rate = patch[1][t - 1][1:]
        used = mem
        if t == 0:
            before = x0
            weighted = x0 * obs
            z = weighted.flatten(1).sum(1)
            post = weighted / z[:, None, None, None]
            change = torch.zeros_like(mem)
        else:
            if dense:
                kernel = (
                    torch.einsum("ij,bjk,ek->bie", q, mem, k) + base_rate
                ).softmax(-1)
                rr = rate[:, None, None, None]
                source = (1 - rr) * post + rr * post.flip(-1)
                before, post, xi, z = dense473(source, kernel, obs)
            else:
                kernel = kernel473(q, k, mem, base_rate)
                before, post, xi, z = edge473(bit473(post, rate), kernel, obs)
            change = update473(kernel, xi, q, k, dense)
            if role != "frozen":
                mem = (
                    origin
                    + (0.0 if role == "recent" else hold) * (mem - origin)
                    + (-eta if role == "reverse" else eta) * change
                )
        rate = bit_rate473(before, post, sign, coef, bias)
        if dense:
            v = torch.where(mask[:, :, None], post[:, 1].flip(-1), post[:, 1])
            ans = ((post[:, 0] + v).flatten(1)[:, None] @ tab).squeeze(1)
        else:
            ans = b.read466(post, mask, tab)
        preds.append(ans)
        if record:
            assert z.min() > 0
            states.append((used, post, rate))
            logs.append(
                torch.cat(
                    (z[:, None], rate[:, None], change.flatten(1), mem.flatten(1)), 1
                )
            )
            tags.append(fingerprint(post, rate, mem, ans))
    return torch.stack(preds, 1), tags, states, torch.stack(logs, 1) if record else None


def fit_b473(training_data, coef):
    data, x, y = training_data
    fitted = {}
    diary = {}
    for role in ("online", "frozen"):

        def objective(w, mode=role):
            return cost(path_b473(data, x, coef, w, role=mode)[0], y).mean()

        fitted[role], diary[role] = fit(init(60), objective)
    return fitted, diary


def examples(first, n, coef, core, clock):
    groups, sealed, records, locked, signals, _, _, _ = training_source.acquire(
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
        "observed": training_source.digest(x),
        "basic": training_source.digest(basic),
        "labels": training_source.digest(y),
    }
    return (
        (data, wire473([rec[0] for rec in records], coef), y),
        (x, basic, y, record),
        {
            "train": signals,
            "fit": schedule,
            "name": clock.name,
        },
    )


@torch.no_grad()
def run_study473(seeds, experiment, trainer, scheme=None, method="hedge"):
    policy = old.Policy()
    scheme = scheme or "two_bit"
    design = Projection()
    clock = Conditional()

    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    online_train, batch, certificate = examples(first, n, coef, core, clock)
    params, journal, avg, fixed, training_error = train(
        first, n, core, coef, learned.Design(), batch
    )
    extra, diary, witness = training(batch)
    learned_online = trainer(online_train, coef)
    del online_train
    data, skip, sealed, records, calls, signals, paths, options, reader = acquire(
        first, n, coef, core, clock
    )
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
    pred["pooled"] = base.old.full.explicit(data, core)[0]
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
    pred["short_fit"] = base.short_path(x, extra["short_fit"])

    public = [r[0] for r in records]
    assert max(errors) < 1.0e-10
    action = forward(data, core, coef, public, calls, design, pred, errors, options)
    assert torch.equal(torch.stack(reader.trace, 1), pred["memory"])
    log, repair = revise(policy, data, core, public, calls, coef, pred, errors)
    interaction, correct = research467(
        scheme, data, core, public, calls, coef, pred, errors
    )
    early, restore = research468(method, data, core, public, calls, coef, pred, errors)
    stage, repair_stage = research469(data, core, public, calls, coef, pred, errors)
    switch, repair_switch = experiment(
        data, core, public, calls, coef, pred, errors, learned_online
    )
    for value in pred.values():
        rank(value)
    trust = x[..., 10].tolist()
    details, states = action(records)
    pred["repair_updated"] = repair(records)
    rank(pred["repair_updated"])
    pred["repair_triplet"] = correct(records)
    rank(pred["repair_triplet"])
    pred["repair_early"] = restore(records)
    rank(pred["repair_early"])
    pred["repair_stage"] = repair_stage(records)
    rank(pred["repair_stage"])
    pred["repair_switch"] = repair_switch(records)
    rank(pred["repair_switch"])
    assert reader.states == states[0] and reader.rows == details["rows"]
    assert max(errors) < 1.0e-10
    gold = targets(sealed, pred["memory"])
    z = {
        "search": counts(calls),
        "stream_error": max(errors),
        "gold": gold.tolist(),
        "predictions": {k: v.tolist() for k, v in pred.items()},
        "checks": calls,
        "options": options,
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

    z.update(
        switch=switch,
        stage=stage,
        early=early,
        interaction=interaction,
        method=policy.name,
        log=log,
        clock=certificate,
        signals=signals,
        paths=paths,
    )
    return z


def research_b473(data, core, public, calls, coef, pred, errors, trained):
    info, previous = prev.research473(data, core, public, calls, coef, pred, errors)
    pred["conditional473"] = pred.pop("switch")
    pred["conditional_check473"] = pred.pop("switch_check")
    fitted, diary = trained
    w = fitted["online"]
    ids = torch.arange(len(calls))

    def build(records, controls):
        initial = wire473(records, coef)

        def run(role="online", **kwargs):
            return path_b473(data, initial, coef, w, role, **kwargs)

        path, tags, states, log = run(record=True)
        direct = run(dense=True, record=True)
        errors.extend((close(path, direct[0]), close(log, direct[3])))
        for left, right in zip(states, direct[2], strict=True):
            errors.extend(close(l, r) for l, r in zip(left, right, strict=True))
        if controls:
            info.update(
                method="edge",
                edge_log=log.tolist(),
                edge_tags=tags,
                edge_weights={key: v.tolist() for key, v in fitted.items()},
                edge_training=diary,
            )
            pred["switch"] = path
            pred["switch_check"] = direct[0]
            frozen = run("frozen", record=True)
            for role in OPERATORS:
                pred[role + "_b473"] = frozen[0] if role == "frozen" else run(role)[0]
            pred["output_b473"] = run(patch=(states, frozen[2]))[0]
            pred["static_b473"] = path_b473(
                data, initial, coef, fitted["frozen"], "frozen"
            )[0]
            assert torch.equal(path[:, :2], frozen[0][:, :2])
            for size in range(1, 21):
                short = path_b473(
                    prev.a.prefix471(data, ids, size),
                    initial,
                    coef,
                    w,
                    size=size,
                    record=True,
                )
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[3], log[:, :size])
                )
        return path, tags, log

    path, tags, log = build(public, True)

    def repair(records):
        rank(previous(records))
        clean = [prev.a.flip(x[0], x[1]) for x in records]
        fixed, restored, notes = build(clean, False)
        for src, original, expected, values in (
            (public, path, tags, log),
            (clean, fixed, restored, notes),
        ):
            replay, got, entries = build(src, False)
            assert (
                expected == got
                and torch.equal(original, replay)
                and torch.equal(values, entries)
            )
        info["edge_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return run_study473(seeds, research_b473, fit_b473)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
