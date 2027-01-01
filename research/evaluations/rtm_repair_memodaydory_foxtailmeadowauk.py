"""One check, unchanged current odds and late effects of the resulting memory."""

import json

import numpy as np
import rtm_repair_memodaydory_whitetreefalcon as prev
import torch
from rtm_repair_memodaydory_silvermapleauk import expanded474
from rtm_repair_memodaydory_westbrookdove import (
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
    research467,
    research468,
    research469,
    revise,
    targets,
    train,
    training,
    training_source,
)
from rtm_repair_memodaydory_whitetreefalcon import (
    close,
    cost,
    fingerprint,
    fit,
    full_update474,
    init,
    prior469,
    project,
    rank,
    step,
    tick,
)

SEEDS = range(446101001, 446101009)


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
        (data, [rec[0] for rec in records], y, torch.tensor([v[0] for v in calls])),
        (x, basic, y, record),
        {
            "train": signals,
            "fit": schedule,
            "name": clock.name,
        },
    )


@torch.no_grad()
def run_study475(seeds, experiment, trainer, scheme=None, method="hedge"):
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


def equiv475(x, mask):
    return torch.stack(
        (x[:, 0], torch.where(mask[:, :, None], x[:, 1].flip(-1), x[:, 1])), 1
    )


def write_a475(x, y, mask, tab, w, role):
    p = equiv475(x, mask)
    features = (p - equiv475(y, mask)).sum(1).flatten(1)
    v = 4 * torch.tanh(
        torch.tanh(4 * features @ w[:40].view(20, 2)) @ w[40:].view(2, 10)
    )
    if role == "reverse":
        v = -v
    if role == "rotate":
        v = v.roll(1, 1)
    lo = torch.minimum(p[:, 0, :, 0], p[:, 1, :, 1])
    hi = torch.minimum(p[:, 0, :, 1], p[:, 1, :, 0])
    den = lo * v.exp() + hi
    d = lo * hi * torch.expm1(v) / torch.where(den > 0, den, 1.0)
    shift = torch.stack((d, -d), -1)
    return equiv475(p + torch.stack((shift, -shift), 1), mask)


def normalize475(x):
    return x / x.flatten(1).sum(1)[:, None, None, None]


def path475(
    data,
    coef,
    origin,
    at,
    w,
    writer=write_a475,
    role="live",
    size=20,
    dense=False,
    record=False,
    restore=None,
):
    weights, slices = origin
    start = (slices * weights[:, :, None, None, None]).sum(1)
    reset = step.return_table(start)
    compact = step.compact473(reset)
    g = start.new_full((len(start),), 0.5)
    ids = torch.arange(len(g))
    tags, notes, out, states = [], [], [], []
    table = post = ab = rates = None
    gain = None
    for t in range(size):
        sign, mask, tab, obs = tick(data, ids, t)
        basic = data[7][ids, t]
        if role == "skip":
            obs = basic
        if t == 0:
            before = project(start)
            joint = start * obs[:, :, step.LABEL]
            post = project(joint) / joint.flatten(1).sum(1)[:, None, None, None]
            table = step.return_table(joint)
            den = project(joint).sum((1, 3))
            table = torch.where(den[:, None, step.LABEL, None] > 0, table, reset)
            ab = step.compact473(table)
        elif dense:
            joint, hi = expanded474(post[:, None], table, reset, rates, g)
            before, post, table, g = full_update474(
                joint, hi, reset, obs, post.new_zeros(len(post), 1), g
            )
            ab = step.compact473(table)
        else:
            before, post, ab, hi, _, z = step.observe473(
                post, ab, compact, rates, g, obs
            )
            g = 0.05 + 0.9 * (g * hi / z)
        rates = step.rates473(before, post, sign, coef)
        hit = ids[at == t]
        if len(hit) and role not in ("zero", "skip"):
            x = post[hit]
            y = normalize475(before[hit] * basic[hit])
            new = writer(x, y, mask[hit], tab[hit], w, role)
            if role == "output":
                if gain is None:
                    gain = torch.ones_like(post)
                safe = torch.where(x > 0, x, 1.0)
                gain = gain.index_copy(0, hit, torch.where(x > 0, new / safe, 1.0))
            else:
                post = post.index_copy(0, hit, new)
        active = post if gain is None else normalize475(post * gain)
        if dense:
            visible = equiv475(active, mask).sum(1).flatten(1)
            ans = (visible[:, None] @ tab).squeeze(1)
        else:
            ans = step.b.read466(active, mask, tab)
        out.append(ans)
        if restore is not None:
            rows = ids[(at >= 0) & (at + 1 == t)]
            post, ab, rates, g = [
                v.index_copy(0, rows, z[rows])
                for v, z in zip((post, ab, rates, g), restore[t], strict=True)
            ]
        if record:
            assert post.min() >= -1.0e-12 and post.max() <= 1 + 1.0e-12
            close(post.flatten(1).sum(1), torch.ones_like(g))
            states.append((post, ab, rates, g))
            tags.append(fingerprint(post, ab, compact, rates, g, ans))
            notes.append(
                torch.cat((post.flatten(1), ab.flatten(1), rates, g[:, None]), 1)
            )
    return torch.stack(out, 1), tags, torch.stack(notes, 1) if record else None, states


def train475(batch, coef, writer, roles=("live", "output")):
    data, records, y, at = batch
    origin = prior469(records, coef)
    delayed = torch.arange(20)[None] >= at[:, None] + 2
    assert delayed.all(dim=0)[-1] and delayed.sum(1).min() >= 2
    fitted, diary = {}, {}
    for role in roles:

        def objective(w, mode=role):
            p = path475(data, coef, origin, at, w, writer, mode)[0]
            return ((cost(p, y) * delayed).sum(1) / delayed.sum(1)).mean()

        fitted[role], diary[role] = fit(init(60), objective)
    return fitted, diary


def fit_a475(batch, coef):
    return prev.fit_c474(batch[:3], coef), *train475(batch, coef, write_a475)


def experiment475(
    data,
    public,
    calls,
    coef,
    pred,
    errors,
    info,
    previous,
    fitted,
    diary,
    writer,
    key,
    suffix,
    extra=None,
):
    w = fitted["live"]
    at = torch.tensor([v[0] for v in calls])
    ids = torch.arange(len(calls))
    tm = torch.arange(20)[None] - at[:, None]

    def build(records, controls):
        origin = prior469(records, coef)

        def run(role="live", weights=w, **kwargs):
            return path475(data, coef, origin, at, weights, writer, role, **kwargs)

        path, tags, log, states = run(record=True)
        ref, _, dense, _checks = run(dense=True, record=True)
        errors.extend((close(path, ref), close(log, dense)))
        if controls:
            for k, v in {
                "log": log.tolist(),
                "tags": tags,
                "weights": {k: v.tolist() for k, v in fitted.items()},
                "training": diary,
            }.items():
                info[key + "_" + k] = v
            info["method"] = key
            pred["switch"] = path
            pred["switch_check"] = ref
            still = run("zero", record=True)
            cut = run(restore=still[3])[0]
            pred["zero_" + suffix] = still[0]
            pred["cut_" + suffix] = cut
            for mode in ("reverse", "rotate", "output", "skip"):
                pred[mode + "_" + suffix] = run(mode)[0]
            pred["refit_" + suffix] = run("output", fitted["output"])[0]
            errors.extend(
                [
                    close(still[0], pred["conditional473"]),
                    close(path[tm <= 0], still[0][tm <= 0]),
                    close(cut[tm <= 1], path[tm <= 1]),
                    close(cut[tm >= 2], still[0][tm >= 2]),
                ]
            )
            for name in ("reverse", "rotate", "output", "refit"):
                errors.append(close(pred[name + "_" + suffix][tm <= 0], path[tm <= 0]))
            if extra is not None:
                extra(run, states, still, tm)
            for size in range(1, 21):
                known = torch.where(at < size, at, -1)
                short = path475(
                    step.a.prefix471(data, ids, size),
                    coef,
                    origin,
                    known,
                    w,
                    writer,
                    size=size,
                    record=True,
                )
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[2], log[:, :size])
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
        info[key + "_restored"] = restored
        return fixed

    return info, repair


def research_a475(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary = trained
    info, previous = prev.research_c474(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["speed474"] = pred.pop("switch")
    pred["speed_check474"] = pred.pop("switch_check")
    return experiment475(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        fitted,
        diary,
        write_a475,
        "one",
        "a475",
    )


def study(seeds):
    return run_study475(seeds, research_a475, fit_a475)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
