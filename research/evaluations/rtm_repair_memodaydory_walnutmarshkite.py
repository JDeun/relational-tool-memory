"""Deterministic forecasts and a separate fresh-process miniature CPU diagnostic."""

import json
import pickle
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns as now

import numpy as np
import rtm_repair_memodaydory_saffroncoastlark as candidate
import rtm_repair_memodaydory_tawnybirchrail as engine
import rtm_repair_memodaydory_wheatrobin as learn
import torch
from rtm_repair_memodaydory_tawnybirchrail import (
    core,
    g,
    law,
    layer3,
    z,
)
from rtm_repair_memodaydory_tawnybirchrail import (
    world as envworld,
)

world, b = engine.run.common.split, engine.engine.b
gen = engine.g
RATE = 0.175
SEEDS = range(149501001, 149501004)
ARMS = tuple(
    name + "_" + option
    for option in ("keep", "rebuild")
    for name in (
        "memory",
        "external",
        "standard",
        "ee",
        "soft",
        "plain",
        "fast",
        "always",
        "raw",
        "adapter",
        "preset",
        "reference",
    )
)


def lean(system, par, pre, view, cue, first):
    x = envworld.likelihood(first, par)
    a = engine.run.common.previous.previous.excluded_product(x) * (1.0 / 35)
    vals = a / a.sum(1, keepdims=True)
    tab = engine.run.live.predict(vals, system[4], cue, par, True)
    bank = core.Channel(pre, view, tab)
    bank.branch = "uu"
    return bank


def lookup(view, i, net, k, event, obs, enabled, compute=g.evidence):
    if not enabled:
        return compute(net, k, event, obs)
    if not hasattr(view, "memo"):
        view.memo = {}
        view.audit_counts = [0, 0]
    key = pickle.dumps((event, obs), protocol=5)
    old = view.memo.get(i)
    if old is not None and key == old[0] and net is old[2] and k is old[3]:
        view.audit_counts[0] += 1
        return old[1]
    value = compute(net, k, event, obs)
    value.flags.writeable = False
    view.memo[i] = (key, value, net, k)
    view.audit_counts[1] += 1
    return value


def cost(view):
    entries = getattr(view, "memo", {})
    return [
        *getattr(view, "audit_counts", [0, 0]),
        len(entries),
        sum(len(key) + value.nbytes for key, value, *_ in entries.values()),
    ]


def all_rows(values, x, rule, channel=None):
    raw, p, region = values
    if not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("invalid evidence")
    m = x.mean(1)
    if not (m > 0.0).all() or not np.isfinite(m).all():
        raise ValueError("empty likelihood row")
    y = x / m[:, None]
    if np.any((y == 0) & (x > 0)):
        raise ValueError("row scaling lost support")
    level = np.asarray(rule, dtype=int)[region]
    strength = 0.5 * level
    if channel is not None:
        channel[:] = strength
        strength = channel
    if not np.isin(strength, [0.0, 0.5, 1.0]).all():
        raise ValueError("invalid strength")
    result = raw.copy()
    idx = np.flatnonzero(strength)
    if idx.size:
        pos = np.arange(len(y) - 1)
        j = pos + (pos >= idx[:, None])
        v = y - 1.0
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.divide(v, norms, out=np.zeros_like(v), where=norms > 1.0e-12)
        gram = np.clip(v @ v.T, 0.0, 1.0)
        np.fill_diagonal(gram, -1.0)
        # Explicitly exclude each target from the possible neighbors.
        g = gram[j]
        g[np.arange(len(idx)), :, idx] = -1.0
        r = g.max(axis=2)
        diff = r - r.mean(1, keepdims=True)
        u = (0.5 * strength[idx, None] * (1.0 + diff))[:, :, None]
        result[idx] = ((1.0 - u) * y[j] + u).prod(1)
    result *= 0.5 / len(p) + 0.5 * p
    total = result.sum(1, keepdims=True)
    if not (total > 0.0).all():
        raise ValueError("empty unadjusted product")
    return result / total


def constant(evidence, x, rule):
    a, p, r = evidence
    level = np.asarray(rule)[r]
    t = a.copy()
    mean = x.mean(1, keepdims=True)
    if not np.all(mean > 0.0):
        raise ValueError("empty likelihood row")
    for k in (1, 2):
        use = level == k
        if use.any():
            u = k * 0.25
            t[use] = candidate.common.previous.previous.excluded_product(
                (1.0 - u) * x + u * mean
            )[use]
    t *= 0.5 / len(p) + 0.5 * p
    return t / t.sum(1, keepdims=True), r, level


def reduced(evidence, x, rule, channel=None):
    return candidate.similar(evidence, x, rule, channel)[0]


def begin(mode, system, par, pre, prepared, ctx, cue, first, view, audit):
    recurrent = mode in ("memory", "plain", "preset")
    if recurrent:
        bank = candidate.base.mem.Recurrent(pre, prepared, ctx[3])
        w = candidate.decode(bank.trace)
    else:
        w = candidate.decode(ctx[3])
    parts = envworld.slots(ctx)
    if mode == "always":
        p = candidate.common.previous.common_prior(parts, w)
        mix = 0.5 / len(p) + 0.5 * p
        policy = np.broadcast_to(mix, (len(cue), len(p)))
        policy = policy / policy.sum(1, keepdims=True)
        levels = np.zeros(len(cue), dtype=int)
        if audit:
            evidence = candidate.data(parts, w, envworld.likelihood(first, par))
            np.testing.assert_array_equal(
                policy, candidate.tempered(evidence, [0] * 4)[0]
            )
    elif mode == "standard":
        x = envworld.likelihood(first, par)
        evidence = candidate.data(parts, w, x)
        policy, _, levels = constant(evidence, x, par["source"])
        if audit:
            np.testing.assert_allclose(
                policy,
                candidate.dissonance(evidence, x, par["source"], policy="flat")[0],
                rtol=0.0,
                atol=1.0e-12,
            )
    else:
        x = envworld.likelihood(first, par)
        evidence = candidate.data(parts, w, x)
        rule = [1] * 4 if mode in ("preset", "reference") else par["source"]
        channel = bank.s[:, 3, 0, 0] if recurrent else None
        if mode == "plain":
            levels = np.asarray(rule)[evidence[2]]
            policy = all_rows(evidence, x, rule, channel)
        else:
            levels = np.asarray(rule)[evidence[2]]
            policy = reduced(evidence, x, rule, channel)
            if audit:
                np.testing.assert_allclose(
                    policy, all_rows(evidence, x, rule), rtol=0.0, atol=1.0e-12
                )
                np.testing.assert_allclose(
                    policy,
                    candidate.literal_similar(parts, w, x, rule)[0],
                    atol=1.0e-12,
                    rtol=0.0,
                )
    if mode != "always":
        if not hasattr(view, "partial"):
            view.partial = [0, 0, 0]
        view.partial[0] += len(levels)
        view.partial[1] += int((levels == 0).sum())
        view.partial[2] += int((levels == 1).sum())
    table = candidate.live.predict(policy, system[4], cue, par, True)
    if recurrent:
        bank.install(table)
    else:
        bank = core.Channel(pre, prepared, table)
    bank.branch = "rr"
    bank.levels = levels
    return bank


def chain(view, par, past, notes, blocks, fixed=None, audit=False):
    common = candidate
    base, _head, _, net, _rho, k, _ = view.system
    enabled = True
    mode = (
        "memory"
        if view.mode in ("plain", "preset")
        else ("external" if view.mode in ("always", "reference") else view.mode)
    )
    start = now()
    if mode != "fast":
        evidence = g.evidence(net, k, past, notes)
        ctx = (
            law.start(evidence, par)
            if mode in ("raw", "adapter")
            else common.restart(layer3.posterior(evidence, par), par)
        )
    clocks = [0, now() - start, 0, 0, 0]
    trace = []
    logs = []
    for i, (dev, obs, event, x, y, future, rank) in enumerate(blocks):
        t0 = now()
        first = lookup(view, 2 * i, net, k, event, obs, enabled)
        t1 = now()
        (cue, row, signs, q), s = view.features(i, x, par)
        prepared = core.prepare(view.pre, event)
        if view.mode in (
            "memory",
            "external",
            "standard",
            "plain",
            "always",
            "preset",
            "reference",
        ):
            bank = begin(
                view.mode,
                view.system,
                par,
                view.pre,
                prepared,
                ctx,
                cue,
                first,
                view,
                audit or getattr(view, "validate", False),
            )
            action_bank = bank
        elif mode == "fast":
            action_bank = bank = lean(view.system, par, view.pre, prepared, cue, first)
            if getattr(view, "validate", False):
                a = engine.run.common.previous.previous.excluded_product(
                    envworld.likelihood(first, par)
                )
                region = np.zeros(len(a), dtype=int)
                f = candidate.decide(
                    (a, np.full(a.shape[1], 1.0 / a.shape[1]), region), [0] * 4
                )[0]
                ref = candidate.live.predict(f, view.system[4], cue, par, True)
                np.testing.assert_array_equal(bank.read(), core.norm(ref * prepared[0]))
        else:
            _tab, bank, _action_tab, action_bank = common.build(
                mode, view.system, par, view.pre, prepared, ctx, cue, first, row, s, q
            )
        view.routes.append(getattr(bank, "branch", "--"))
        if audit:
            assert np.array_equal(bank.trace, ctx[3])
            assert np.count_nonzero(bank.s[1:, :3, 0]) == 0
            assert np.array_equal(cue, obs)
            identity = bank.levels * 0.5
            assert np.isin(identity, [0.0, 0.5, 1.0]).all()
            assert np.array_equal(identity, bank.s[:, 3, 0, 0])
        choice = envworld.prev.world.best(
            envworld.prev.world.tied(event, action_bank.score(dev.task, event)), rank
        )
        if audit:
            state = bank.s.copy()
        t2 = now()
        rec = z.execute(dev, event, choice) if fixed is None else fixed[i]
        logs.append(rec)
        truth, side, seen = g.c.query(dev, dev.task)
        t3 = now()
        val = common.update(mode, bank, rec).round(12)
        pred = g.c.infer(g.c.take(val, dev.task), side, seen)
        t4 = now()
        if mode != "fast":
            like = lookup(view, 2 * i + 1, net, k, rec, obs, enabled)
            ctx = candidate.advance(mode, ctx, first, like, par, bank, i)
        if audit:
            assert np.array_equal(identity, bank.s[:, 3, 0, 0])
            if i == 0:
                assert ctx[1] is ctx[2] and not ctx[2].flags.writeable
            assert np.array_equal(bank.trace, ctx[3])
            assert np.array_equal(val, bank.answer().round(12))
            assert not np.shares_memory(bank.s, ctx[3])
        t5 = now()
        continued = view.follow(i, x, future, s)
        t6 = now()
        clocks[0] += t3 - t2
        clocks[1] += t1 - t0 + t5 - t4
        clocks[2] += t2 - t1
        clocks[3] += t4 - t3
        clocks[4] += t6 - t5
        item = (
            rec.j,
            rec.z,
            pred,
            signs.numpy(),
            truth == pred,
            (signs == y).numpy(),
            choice,
            continued,
        )
        if audit:
            full = torch.cat((x, future), 1)
            for j in range(3):
                full = base.layer(full, j)
            assert abs(continued - full[:, 8:].numpy()).max() < 1.0e-10
            item += (*ctx, state, bank.s, val, np.array(identity))
        trace.append(item)
    return trace, logs, clocks


def train(seed, folder):
    t0 = now()
    rng = np.random.default_rng(seed)
    base, head, dec = b.i.fit(seed, rng)
    env = np.random.default_rng(seed + 90000)
    net, rho = gen.train(env)
    system = (base, head, dec[0], net, rho, b.f.kernel(rho), gen.links(env))
    with torch.no_grad():
        t1 = now()
        params = learn.train_routes(system, dec[1], seed, RATE)
        t2 = now()
        params["switch"] = engine.run.learn_switch(system, params, seed, RATE)
        engine.run.attach(params)
        t3 = now()
    (folder / "fit.json").write_text(json.dumps(params, allow_nan=False))
    np.savez(
        folder / "fit.npz",
        **{k: t.numpy() for k, t in base.w.items()},
        head=head.numpy(),
        decoder=dec[0].numpy(),
        second=dec[1].numpy(),
    )

    return [t1 - t0, t2 - t1, t3 - t2]


def load(seed, folder, arm):
    _, _, base, _ = b.i.j.r.init(seed)
    with np.load(folder / "fit.npz", allow_pickle=False) as data:
        base.w = {k: torch.from_numpy(data[k]) for k in base.w}
        d = torch.from_numpy(data["decoder"]) if arm.startswith("adapter") else None
        D = None
        head = torch.from_numpy(data["head"])
    return base, head, d, json.loads((folder / "fit.json").read_text()), D


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def paths301():
    return [(23 + i, 23 + (i + 5) % 12, 23 + (i + 11) % 12) for i in range(12)]


def order(seed):
    offset = 4 * (seed % 1000 - 1)
    return [(i + offset) % 12 for i in range(8)]


def modes(index, shared):
    j = (7 * index + 11 * shared) % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def exercise(system, params, D, arm, seed, shared, paths, record=None):
    before = peak()
    history = []
    times = []
    for idx in paths:
        begin = now()
        rng = np.random.default_rng(seed + 71000 + 100 * (seed % 1000 - 1) + idx)
        view = engine.View(system, arm, shared)
        view.validate = record is not None
        past, notes, blocks = engine.draw(
            rng,
            np.random.default_rng(seed + 11000 + 100 * (seed % 1000 - 1) + idx),
            system[-1],
            paths301()[idx],
            RATE,
            idx % 2 == 0,
        )
        prep = now() - begin
        trace, logs, clock = chain(view, params, past, notes, blocks)
        clock[0] += prep
        if record is not None:
            record.append(trace)
        history.append((view, past, notes, blocks, trace, logs))
        times.append([now() - begin, *clock])
    initial = peak()
    refs = []
    for stage in range(3):
        for i, (view, past, notes, blocks, trace, logs) in enumerate(history):
            begin = now()
            if stage == 1:
                source = notes
            else:
                source = notes.copy()
                source[:17, 3] *= -1
            active = blocks if shared or stage == 1 else engine.alter(blocks)
            modified = chain(view, params, past, source, active)[0]
            times[i].append(now() - begin)
            if record is not None:
                record.append(modified)
            if stage == 0:
                refs.append(modified)
            else:
                assert engine.prior.same(modified, trace if stage == 1 else refs[i])
    end = peak()
    scores = []
    acts = []
    preds = []
    generals = []
    for view, past, notes, blocks, trace, logs in history:
        ok = np.concatenate([r[4] for r in trace])
        scores.append(
            [
                int(ok[:, :, 0].sum()),
                int(ok[:, :, 1].sum()),
                int(ok.all(-1).sum()),
                sum(int(r[5].sum()) for r in trace),
            ]
        )
        acts.append(np.concatenate([r[0] for r in trace]))
        preds.append(np.concatenate([r[2] for r in trace]))
        generals.append(
            np.concatenate(
                [np.column_stack((r[3], r[7].reshape(len(r[3]), -1))) for r in trace]
            )
        )
    ns = np.array(times)
    cold = ns[:, 0]
    total = cold + ns[:, 6:].sum(1)
    hits = sum(r[2] for r in scores)

    def metrics(t):
        return [
            int(t.sum()),
            float(np.median(t)),
            float(np.quantile(t, 0.95)),
            float(t.sum() / hits),
        ]

    info = {
        "seed": seed,
        "arm": arm,
        "shared": shared,
        "params": params,
        "ns": times,
        "before": before,
        "initial": initial,
        "peak": end,
        "cold": metrics(cold),
        "total": metrics(total),
        "scores": scores,
        "order": paths,
        "routes": [
            [v.routes.count(k) for k in (*world.PAIRS, "rr", "uu")] for v, *_ in history
        ],
        "views": np.sum(
            [
                [*v.sizes(), *cost(v), *getattr(v, "partial", [0, 0, 0])]
                for v, *_ in history
            ],
            axis=0,
        ).tolist(),
        "counts": np.sum([v.c for v, *_ in history], 0).tolist(),
    }
    return info, np.array(acts), np.array(preds), np.array(generals)


@torch.no_grad()
def run(seed, folder, arm, shared, record=None):
    torch.set_num_threads(1)
    base, head, d, params, D = load(seed, folder, arm)
    rng = np.random.default_rng(seed + 90000)
    net, rho = gen.train(rng)
    system = base, head, d, net, rho, b.f.kernel(rho), gen.links(rng)
    return exercise(system, params, D, arm, seed, shared, order(seed), record)


@torch.no_grad()
def edit_check(seed, folder):
    base, head, decoder, params, _ = load(seed, folder, "memory_keep")
    rng = np.random.default_rng(seed + 90000)
    net, rho = gen.train(rng)
    system = base, head, decoder, net, rho, b.f.kernel(rho), gen.links(rng)
    i = order(seed)[0]
    offset = seed + 100 * (seed % 1000 - 1) + i
    past, notes, blocks = engine.draw(
        np.random.default_rng(offset + 71000),
        np.random.default_rng(offset + 11000),
        system[-1],
        paths301()[i],
        RATE,
        i % 2 == 0,
    )
    view = engine.View(system, "memory_keep", True)

    def replay(data, fixed=None, seq=blocks, fresh=False):
        v = engine.View(system, "memory_rebuild", False) if fresh else view
        return chain(v, params, past, data, seq, fixed, True)[:2]

    first, logs = replay(notes)
    changed = notes.copy()
    changed[:17, 3] *= -1
    counts = []
    for fixed in (logs, None):
        edit, _ = replay(changed, fixed)
        assert engine.prior.same(edit, replay(changed, fixed, fresh=True)[0])
        assert engine.prior.same(first, replay(notes, fixed)[0])
        assert engine.prior.same(edit, replay(changed, fixed)[0])
        assert all(np.array_equal(x[7], y[7]) for x, y in zip(first, edit, strict=True))
        counts.append(
            [
                sum(
                    int(np.count_nonzero(x[6] != y[6]))
                    for x, y in zip(first, edit, strict=True)
                ),
                sum(
                    int(not np.array_equal(x[11], y[11]))
                    for x, y in zip(first, edit, strict=True)
                ),
                sum(
                    int((x[2] != y[2]).any(-1).sum())
                    for x, y in zip(first, edit, strict=True)
                ),
            ]
        )
    for prefix in (False, True):
        seq = engine.alter(blocks, prefix)
        altered = replay(notes, seq=seq)[0]
        assert engine.prior.same(altered, replay(notes, seq=seq, fresh=True)[0])
        assert engine.prior.same(first, replay(notes)[0])
        assert not np.array_equal(first[2][7], altered[2][7])
    return counts


def study(seeds=SEEDS):
    torch.set_num_threads(1)
    out = []
    for seed in seeds:
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            train(seed, folder)
            edits = edit_check(seed, folder)
            for shared in (False, True):
                audits = {
                    k + "_" + suffix: []
                    for k in (
                        "fast",
                        "always",
                        "memory",
                        "external",
                        "plain",
                        "standard",
                        "preset",
                        "reference",
                    )
                    for suffix in ("keep", "rebuild")
                }
                arms = {k: run(seed, folder, k, shared, audits.get(k)) for k in ARMS}
                for a, b0 in [
                    ("memory", "external"),
                    ("memory", "plain"),
                    ("preset", "reference"),
                ]:
                    for suffix in ("_keep", "_rebuild"):
                        x, y = audits[a + suffix], audits[b0 + suffix]
                        assert len(x) == len(y) == 32
                        for xp, yp in zip(x, y, strict=True):
                            assert engine.prior.same(xp, yp)
                del audits

                def compare(v, arms=arms):
                    return [
                        int((v[1] != arms["memory_keep"][1]).sum()),
                        int((v[2] != arms["memory_keep"][2]).any(-1).sum()),
                    ]

                assert all(
                    np.array_equal(a[3], arms["memory_keep"][3]) for a in arms.values()
                )
                assert all(
                    compare(arms[k]) == [0, 0]
                    for k in ("external_keep", "external_rebuild", "memory_rebuild")
                )
                for suffix in ("_keep", "_rebuild"):
                    for j in (1, 2, 3):
                        np.testing.assert_array_equal(
                            arms["preset" + suffix][j], arms["reference" + suffix][j]
                        )
                    assert arms["preset" + suffix][0]["views"][8:] == [2048, 0, 2048]
                assert (
                    arms["memory_keep"][0]["routes"]
                    == arms["external_keep"][0]["routes"]
                )
                for key in ARMS[:12]:
                    assert all(
                        np.array_equal(u, v)
                        for u, v in zip(
                            arms[key][1:],
                            arms[key.replace("_keep", "_rebuild")][1:],
                            strict=True,
                        )
                    )
                out.append(
                    {
                        "seed": seed,
                        "edits": edits,
                        "order": arms["memory_keep"][0]["order"],
                        "params": json.loads((folder / "fit.json").read_text()),
                        "shared": shared,
                        "scores": {k: y[0]["scores"] for k, y in arms.items()},
                        "changes": {k: compare(y) for k, y in arms.items()},
                        "counts": {k: y[0]["counts"] for k, y in arms.items()},
                        "routes": {k: y[0]["routes"] for k, y in arms.items()},
                        "views": {k: y[0]["views"] for k, y in arms.items()},
                    }
                )
    return out


def measure():
    if sys.platform != "darwin":
        raise ValueError("expected Darwin RSS in bytes")
    torch.set_num_threads(1)
    out = []
    for j, seed in enumerate(SEEDS):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            training = train(seed, folder)
            for shared in (j % 2, 1 - j % 2):
                for arm in modes(j, shared):
                    raw = subprocess.check_output(
                        [
                            sys.executable,
                            __file__,
                            "worker",
                            str(seed),
                            str(folder),
                            arm,
                            str(shared),
                        ],
                        text=True,
                    )
                    out.append(dict(json.loads(raw), fit_ns=training))
    return out


def validate(rows, ref):
    assert len(rows) == 144 and len(ref) == 6
    for j, r in enumerate(rows):
        i, pos = divmod(j, 48)
        flag = bool((pos // 24 + i) % 2)
        arm = modes(i, int(flag))[pos % 24]
        baseline = ref[2 * i + int(flag)]
        assert r["arm"] == arm and r["shared"] == baseline["shared"] == flag
        assert r["seed"] == baseline["seed"] == SEEDS[i] and r["order"] == order(
            SEEDS[i]
        )
        assert len(r["fit_ns"]) == 3 and min(r["fit_ns"]) > 0
        assert rows[48 * i]["fit_ns"] == r["fit_ns"]
        assert r["params"] == baseline["params"]
        for k in ("scores", "counts", "views", "routes"):
            assert r[k] == baseline[k][arm]
        assert r["peak"] >= r["initial"] >= r["before"] > 0
        ns = np.array(r["ns"])
        assert ns.shape == (8, 9) and np.all(ns > 0)
        assert (ns[:, 0] >= ns[:, 1:6].sum(1)).all()
        hits = sum(s[2] for s in r["scores"])
        for k, t in (("cold", ns[:, 0]), ("total", ns[:, 0] + ns[:, 6:].sum(1))):
            assert r[k] == [
                int(t.sum()),
                np.median(t),
                np.quantile(t, 0.95),
                t.sum() / hits,
            ]
    return "verified"


if __name__ == "__main__":
    if len(sys.argv) == 1:
        out = study()
    elif sys.argv[1] == "worker":
        out = run(
            int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], bool(int(sys.argv[5]))
        )[0]
    elif sys.argv[1] == "verify":
        out = validate(*[json.loads(Path(p).read_text()) for p in sys.argv[2:]])
    elif sys.argv[1] == "measure":
        out = measure()
    else:
        raise ValueError("unknown mode")
    print(json.dumps(out, sort_keys=True, allow_nan=False))
