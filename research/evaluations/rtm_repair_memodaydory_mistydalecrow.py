"""A prospective test of gating a single check with the past reliability posterior."""

import json

import torch
from rtm_repair_memodaydory_hazelwoodpetrel import (
    CONTROLS,
    FITS,
    HISTORY,
    a,
    as_json,
    effect,
    env,
    fit_paths,
    path,
    stage,
    step,
)

SEEDS = range(466701001, 466701009)


def accept(prob):
    return prob[:, 0] < 0.5


def decide485(data, coef, origin, reverse=False, size=20):
    use = accept(origin[0])
    if reverse:
        use = ~use
    observed = list(data)
    observed[3] = torch.where(use[:, None, None, None, None], data[3], data[7])
    return step.compact_path473(observed, coef, origin, size=size), observed


def verify_gate485(data, coef, origin, public, records, pred, errors):
    ids = torch.arange(len(public))
    gate, obs = decide485(data, coef, origin)
    expanded = step.external473(obs, coef, origin)
    errors.extend(
        a.close(gate[j], expanded[k])
        for j, k in [(0, 0), (2, 1), (3, 2), (4, 3), (5, 4)]
    )
    pred["gate"] = gate[0]
    pred["gate_external"] = expanded[0]
    pred["opposite"] = decide485(data, coef, origin, True)[0][0]
    v, n = pred["base"], pred["noverify"]
    errors.append(a.close(gate[0], torch.where(accept(origin[0])[:, None, None], v, n)))
    trust = origin[0][:, 0, None, None]
    pred["mix"] = trust * n + (1.0 - trust) * v
    for size in range(1, 21):
        prefix = step.a.prefix471(data, ids, size)
        q = decide485(prefix, coef, origin, size=size)[0]
        assert torch.equal(q[0], gate[0][:, :size]) and q[1] == gate[1][:size]
        assert torch.equal(q[3], gate[3][:, :size])
    clean = [step.a.flip(r[0], r[1]) for r in records]

    def repair(recs):
        o = a.prior469(recs, coef)
        return decide485(data, coef, o)[0], o[0]

    fixed, weights = repair(clean)
    pred["gate_repair"] = fixed[0]
    for src, reference, row in ((public, gate, origin[0]), (clean, fixed, weights)):
        done, w = repair(src)
        assert torch.equal(row, w) and done[1] == reference[1]
        assert all(torch.equal(done[j], reference[j]) for j in (0, 2, 3, 4, 5))
    return {
        "use": accept(origin[0]),
        "restored": accept(weights),
        "corrected": weights,
        "log": gate[3],
    }


@torch.no_grad()
def study(seeds, runner=path, roles=FITS, controls=CONTROLS, history=HISTORY):
    first, n = seeds[0], len(seeds)
    assert list(seeds) == list(range(first, first + n))
    coef = env.a.model.m.fit(first + 50000, n)[1]
    with torch.enable_grad():
        models, _ = env.a.r.train(first + 60000, coef, n)
    core = models["adjust"]
    clock = env.Conditional()
    batch, source, certificate = env.examples(first, n, coef, core, clock)
    params, journal, _, fixed, _ = env.train(
        first, n, core, coef, env.learned.Design(), source
    )
    fits = fit_paths(batch, coef, roles, runner, history)
    train_at = batch[-1].tolist()
    del batch, source
    data, skip, locked, records, calls, *_ = env.acquire(first, n, coef, core, clock)
    assert torch.equal(data[7], skip[3])
    ids = torch.arange(n * 8)
    at = torch.tensor([v[0] for v in calls])
    assert at.min() >= 2 and at.max() <= 16
    public = [rec[0] for rec in records]
    origin = a.prior469(public, coef)
    ctx = a.context478(data, coef, origin, at)
    w = fits["live"][0]
    p, pre, trace = runner(ctx, coef, w, record=True)
    full = runner((*ctx[:-1], True), coef, w, record=True)
    errors = [a.close(x, y) for x, y in zip((p, pre, trace), full, strict=True)]
    base = step.compact_path473(data, coef, origin)[0]
    pred = {"live": p, "before": pre, "external": full[0], "base": base}
    for key in controls:
        pred[key] = runner(ctx, coef, w, key)[0]
    for key in roles:
        if key != "live":
            pred["fit_" + key] = runner(ctx, coef, fits[key][0], key)[0]
    for key, model in history.items():
        pred[key] = model(ctx, coef, fits[key][0])[0]
    parts = env.archive(records, coef)
    features = env.blocks.stream(data, core, parts)[0]
    for k in ("adapter", "output"):
        offset = env.blocks.residual(features, params[k])
        pred[k] = env.blocks.expert(features, params["blocks"], fixed, offset, k)
    pred["adjust"] = env.blocks.b.forward(data, core, "full", 0)
    pred["direct"] = env.mix(
        features, env.blocks.gate(features, params["direct"]).sigmoid()
    )
    pred["phase112"] = stage.causefree469(data, coef, origin, at)
    pred["stage_full"] = stage.stages_reference469(
        data, core, coef, origin, at, "full"
    )[0]
    tm = torch.arange(20)[None] - at[:, None]
    errors.extend(
        (
            a.close(pred["prior"], pre),
            a.close(p[tm <= 1], base[tm <= 1]),
            a.close(pred["open"][tm == 2], p[tm == 2]),
            a.close(pred["open"][tm != 2], pred["none"][tm != 2]),
        )
    )
    ref = runner(ctx, coef, w, "none", True)
    errors.append(a.close(ref[1][tm == 2], base[tm == 2]))
    point = (ref[1][ids, at + 2], ref[2][ids, at + 2, -1])
    probe = effect(ctx, trace, point, pre[ids, at + 2])
    errors.append(probe["error"])
    for length in range(1, 21):
        visible = step.a.prefix471(data, ids, length)
        known = torch.where(at < length, at, -1)
        short = runner(
            a.context478(visible, coef, origin, known, length), coef, w, record=True
        )
        assert all(
            torch.equal(prev[:, :length], current)
            for prev, current in zip((p, pre, trace), short, strict=True)
        )
    clean = [step.a.flip(r[0], r[1]) for r in records]

    def replay(recs):
        c = a.context478(data, coef, a.prior469(recs, coef), at)
        return runner(c, coef, w, record=True)

    repair = replay(clean)
    for src, previous in ((public, (p, pre, trace)), (clean, repair)):
        assert all(
            torch.equal(v, z) for v, z in zip(replay(src), previous, strict=True)
        )
    pred["repair"] = repair[0]
    ledger = verify_gate485(data, coef, origin, public, records, pred, errors)
    for q in pred.values():
        env.rank(q)
    assert max(errors) < 1.0e-10
    gold = env.targets(locked, pred["gate"])
    return as_json(
        {
            "first": first,
            "n": n,
            "gate": ledger,
            "coef": coef,
            "common": core,
            "train_at": train_at,
            "fitted": fits,
            "clock": certificate,
            "initial": origin,
            "sequence": ctx[3],
            "checks": calls,
            "damage": [sum(bits) for _, bits, _ in records],
            "trace": trace,
            "errors": errors,
            "probe": probe,
            "predictions": pred,
            "gold": gold,
            "adapter_training": journal,
        }
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
