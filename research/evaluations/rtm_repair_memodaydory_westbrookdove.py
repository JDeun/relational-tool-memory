"""Learn where to carry evidence about the utility of a phase transition."""

import json

import numpy as np
import rtm_repair_memodaydory_bluewillowskylark as step
import rtm_repair_memodaydory_southernpeakauk as edge
import torch
from rtm_repair_memodaydory_southernpeakauk import (
    Conditional,
    G,
    Projection,
    S,
    Shared,
    a,
    acquire,
    agree,
    archive,
    b,
    base,
    bit473,
    blocks,
    close,
    cost,
    counts,
    fingerprint,
    fit,
    forward,
    init,
    learned,
    mix,
    old,
    prior469,
    project,
    rank,
    research467,
    research468,
    research469,
    revise,
    targets,
    tick,
    train,
    training,
    training_source,
)

SEEDS = range(442501001, 442501009)
ROLES = ("frozen", "negative", "last", "scramble", "swap", "mean")
K = step.K
SG = [S[i] for i in G]
FIRST = [K.index(k) for k in step.FIRST]
TARGET = edge.EYE


def cap473(w, role):
    x = w.reshape(2, 10, 3)
    q, k = (x / (x.square().sum(-1, True) + 0.0001).sqrt()).unbind()
    if role == "swap":
        q, k = k, q
    if role == "scramble":
        k = k.roll(1, 0)
    if role == "mean":
        q = q.mean(0, keepdim=True).expand(10, 3)
    return q, k


def expand473(ab):
    w = ab.new_zeros(len(ab), 2, 10)
    w[:, :, K] = ab
    return w


def fast473(x, ab, reset, rates, p, obs):
    u, v, r = rates.T
    src = bit473(x, r)
    a, b = expand473(ab).unbind(1)
    au = (a * u[:, None])[:, None, :, None]
    bv = (b * v[:, None])[:, None, :, None]
    src_obs = (
        (1 - au - bv) * obs + (au + 0.5 * bv) * obs[:, :, G] + 0.5 * bv * obs[:, :, SG]
    )
    short_obs = 0.90 * obs + 0.05 * (obs[:, :, G] + obs[:, :, S])
    h = (src * src_obs).sum((1, 3))
    d = (src * short_obs).sum((1, 3))
    wp = p[:, None, :, None]
    hi, _, first, mid = step.distribute473(x * wp, ab, rates)
    short = src * (1 - wp)
    low = 0.9 * short + 0.05 * (short[:, :, G] + short[:, :, S])
    ref = expand473(reset)
    first = first + low * ref[:, 0, None, :, None]
    mid = mid + low * ref[:, 1, None, :, None]
    return hi + low, first, mid, h, d


def dense_c473(x, ab, reset, rates, p, obs):
    # Both engines as matrices, with explicit per-origin contributions.
    u, v, r = rates.T
    r = r[:, None, None, None]
    src = (1 - r) * x + r * x.flip(-1)
    a, b = expand473(ab).unbind(1)
    m, n = a * u[:, None], b * v[:, None]
    coeff = torch.stack((1 - m - n, m + n / 2, m * 0, n / 2), 2)
    H = (coeff[:, :, :, None] * TARGET).sum(2)
    D = (x.new_tensor([0.9, 0.05, 0.05, 0.0])[:, None] * TARGET).sum(1)

    def push(matrix):
        joint = src[:, :, :, None, :] * matrix[:, None, :, :, None]
        score = (joint * obs[:, :, None]).sum((1, 3, 4))
        return joint, score

    jh, h = push(H)
    jd, d = push(D[None])
    ph = p[:, None, :, None, None]
    low = (jd * (1 - ph)).sum(2)
    before = (jh * ph).sum(2) + low
    ref = expand473(reset)

    def send(w, j):
        return torch.einsum("nsiu,ni,il->nslu", src, w * p, TARGET[:, j])

    first = send(a - m, 0) + low * ref[:, 0, None, :, None]
    mid = send(b - n, 0) + send(m, 1) + low * ref[:, 1, None, :, None]
    return before, first, mid, h, d


def path_c473(
    data, coef, start, w, role="live", size=20, dense=False, record=False, patch=None
):
    q, k = cap473(w, role)
    reset = step.compact473(step.return_table(start))
    g = start.new_full((len(start),), 0.5)
    mem = start.new_zeros(len(start), 3)
    idx = torch.arange(len(g))
    preds, logs, tags, states = [], [], [], []
    post = ab = rates = None
    for t in range(size):
        sign, mask, tab, obs = tick(data, idx, t)
        if patch is not None:
            mem = patch[0][t][0]
            if t:
                post, ab, rates, g = patch[1][t - 1][1:]
        used = mem
        p = (torch.logit(g)[:, None] + 2 * ((mem @ q.T) * 0.5).tanh()).sigmoid()
        if t:
            move = dense_c473 if dense else fast473
            before, first, mid, h, d = move(post, ab, reset, rates, p, obs)
            weighted = before * obs
            z = weighted.flatten(1).sum(1)
            post = weighted / z[:, None, None, None]
            ab = step.details473(weighted, first * obs, mid * obs, reset)
            wh = (p * h).sum(1)
            change = p * (1 - p) * (h - d) / z[:, None]
            g = 0.05 + 0.90 * wh / z
            if role != "frozen":
                mem = (0 if role == "last" else 0.8) * mem + (
                    -8 if role == "negative" else 8
                ) * (change @ k)
            if record:
                close(z, wh + ((1 - p) * d).sum(1))
        else:
            before = project(start)
            joint = start * obs[:, :, step.LABEL]
            z = joint.flatten(1).sum(1)
            post = project(joint) / z[:, None, None, None]
            total = joint.sum((1, 3))
            den = project(joint).sum((1, 3))[:, None, K]
            take = torch.stack((total[:, :9], total[:, 9:18][:, FIRST]), 1)
            ab = torch.where(den > 0, take / torch.where(den > 0, den, 1.0), reset)
            change = torch.zeros_like(p)
        rates = step.rates473(before, post, sign, coef)
        if dense:
            right = torch.where(mask[:, :, None], post[:, 1].flip(-1), post[:, 1])
            answer = ((post[:, 0] + right).flatten(1)[:, None] @ tab).squeeze(1)
        else:
            answer = b.read466(post, mask, tab)
        preds.append(answer)
        if record:
            assert (
                z.min() > 0
                and ab.min() >= -1.0e-10
                and ab.sum(1).max() <= 1.0 + 1.0e-10
            )
            logs.append(
                torch.cat(
                    (z[:, None], g[:, None], rates, p, change, mem, ab.flatten(1)), 1
                )
            )
            states.append((used, post, ab, rates, g))
            tags.append(fingerprint(post, ab, reset, mem, rates, g, answer))
    return torch.stack(preds, 1), tags, states, torch.stack(logs, 1) if record else None


def joint473(records, coef):
    weights, states = prior469(records, coef)
    return (states * weights[:, :, None, None, None]).sum(1)


def fit_c473(training_data, coef):
    data, records, y = training_data
    weights, states = prior469(records, coef)
    start = (states * weights[:, :, None, None, None]).sum(1)
    prior = (data, project(start), y)
    fitted = {}
    diary = {}
    for role in ("live", "mean"):

        def objective(w, mode=role):
            return cost(path_c473(data, coef, start, w, role=mode)[0], y).mean()

        fitted[role], diary[role] = fit(init(60), objective)
    return edge.fit_b473(prior, coef), fitted, diary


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
        (data, [rec[0] for rec in records], y),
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


def research_c473(data, core, public, calls, coef, pred, errors, trained):
    previous_fit, fitted, diary = trained
    info, previous = edge.research_b473(
        data, core, public, calls, coef, pred, errors, previous_fit
    )
    pred["edge473"] = pred.pop("switch")
    pred["edge_check473"] = pred.pop("switch_check")
    w = fitted["live"]
    ids = torch.arange(len(calls))

    def build(records, controls):
        initial = joint473(records, coef)

        def run(role="live", **kwargs):
            return path_c473(data, coef, initial, w, role, **kwargs)

        path, tags, states, log = run(record=True)
        direct = run(dense=True, record=True)
        errors.extend((close(path, direct[0]), close(log, direct[3])))
        for left, right in zip(states, direct[2], strict=True):
            errors.extend(close(l, r) for l, r in zip(left, right, strict=True))
        if controls:
            info.update(
                method="transfer",
                transfer_log=log.tolist(),
                transfer_tags=tags,
                transfer_weights={key: v.tolist() for key, v in fitted.items()},
                transfer_training=diary,
            )
            pred["switch"] = path
            pred["switch_check"] = direct[0]
            frozen = run("frozen", record=True)
            for role in ROLES:
                pred[role + "_c473"] = frozen[0] if role == "frozen" else run(role)[0]
            pred["output_c473"] = run(patch=(states, frozen[2]))[0]
            pred["shared_c473"] = path_c473(
                data, coef, initial, fitted["mean"], "mean"
            )[0]
            assert torch.equal(path[:, :2], frozen[0][:, :2])
            errors.append(close(frozen[0], pred["conditional473"]))
            for size in range(1, 21):
                short = path_c473(
                    step.a.prefix471(data, ids, size),
                    coef,
                    initial,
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
        clean = [step.a.flip(x[0], x[1]) for x in records]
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
        info["transfer_restored"] = restored
        return fixed

    return info, repair


def study(seeds):
    return run_study473(seeds, research_c473, fit_c473)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
