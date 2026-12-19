"""R778. Distinguish the origin of a memory from its current applicability."""

import numpy as np
import rtm_experience_gate as gate
import torch

from rtm_model.revision_evidence import digest

trial, b, regime = gate.trial, gate.b, gate.regime
ret = regime.ret


def factor(model, obs, base, point, witness, reply):
    stable = (model.fixed + model.waiting) @ obs
    changed = model.active[0].sum((0, 1)) @ obs
    model.observe(obs, base)
    separated = torch.stack([stable, changed, model.fault.clone()])
    if reply is not None:
        likelihood = ((torch.arange(16) >> point) & 1) == reply
        separated *= model.error + (1 - 2 * model.error) * likelihood.double()
    mass, fault, change = model.finish(point, witness, reply)
    joint = separated / model.normalizer
    assert float((joint.sum(0) - mass).abs().max()) < 1e-10
    assert abs(float(joint[1].sum()) - change) < 1e-10 and abs(float(joint[2].sum()) - fault) < 1e-10
    return joint.reshape(3, 8, 2).sum(1)


def trace(first, prior, rows, ledger):
    models = [ret.rel.learn.FIXED(start, prior) for start in (first, prior)]
    w = first.new_tensor([0.5, 0.5])
    result = []
    for i, row in enumerate(rows):
        blocks = torch.stack([factor(m, *row, ledger.get(i)) for m in models])
        w *= torch.stack([m.normalizer for m in models])
        w /= w.sum()
        result.append(w[:, None, None] * blocks)
    return torch.stack(result).numpy()


def gather(weights, groups, run, offset):
    trial.select_fixture(run)
    priors = {(s["split"], s["group"]): ret.histories(weights, s, None) for s in groups}
    for j, s in enumerate(groups):
        split, g = s["split"], s["group"]
        assert (split, g) == (trial.SPLITS[j // 8], j % 8)
        source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
        ledger = {i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)}
        swap = int(digest([run, g, "swap"]), 16) % 2 == j // 8
        first = priors[split, (g + offset) % 8][1] if swap else priors[split, g][0]
        masses = trace(first, weights.prior, inputs[2], ledger)
        ctx = [2 * route + target % 2 for _, route, target, _ in source.surveys]
        yield masses, ctx, swap


def load():
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    table, contexts, sources, causes = [], [], [], []
    for runs, kind, offset in [(b.RETRIEVAL, "budget", 3), (regime.RUNS, "regime", 5)]:
        arc = b.fresh.read(gate.ROOT / f"rtm-autoresearch-{runs[0]}-{kind}-evidence.json.gz")
        assert digest(arc["sealed"]) == arc["seal"]
        for run in runs:
            groups = arc["sealed"]["data"]["groups"][str(run)]
            for j, (masses, ctx, swap) in enumerate(gather(weights, groups, run, offset)):
                table.append(masses)
                contexts.extend(ctx)
                sources.extend([int(swap)] * 64)
                types = np.zeros(64, int)
                if run == runs[0]:
                    s = groups[j]
                    split, g = s["split"], s["group"]
                    start, stop, _ = trial.excursion(trial.domain(split), g)
                    types[start:stop] = 2 if trial.faulty_channel(split, g) else 1
                causes.extend(types)
    return np.concatenate(table), np.asarray(contexts), np.asarray(sources), np.asarray(causes)


def validate(mass, x):
    assert mass.shape == (len(x), 2, 3, 2) and np.min(mass) >= 0
    np.testing.assert_allclose(mass.sum((1, 2, 3)), 1, rtol=0, atol=1e-10)
    joint = mass.sum(2)
    a, c, d, r = x.T
    ref = np.stack([r * (1 - a), r * a, (1 - r) * (1 - c), (1 - r) * c], axis=1)
    np.testing.assert_allclose(joint.reshape(-1, 4), ref, rtol=0, atol=1e-10)
    np.testing.assert_allclose(joint[:, :, 1].sum(1), d, rtol=0, atol=1e-10)
    for i, v in enumerate([a, c]):
        total = joint[:, i].sum(1)
        ok = total > 0
        np.testing.assert_allclose(joint[ok, i, 1] / total[ok], v[ok], rtol=0, atol=1e-10)


def score(mass, source, cause, y):
    idx = np.arange(len(y))
    novel = np.asarray([trial.experiment.PANELS[g].startswith("novel/") for g in idx // 64 % 8])
    direct = mass[:, :, :, 1].sum((1, 2))
    base = (direct - y) ** 2
    selected = {"source": mass[idx, source].sum(1), "cause": mass.sum(1)[idx, cause], "both": mass[idx, source, cause]}
    table = {"direct": float(base.mean()), "counts": np.bincount(cause, minlength=3).tolist()}
    for name, cell in selected.items():
        total = cell.sum(1)
        pred = np.divide(cell[:, 1], total, where=total > 0, out=direct.copy())
        loss = (pred - y) ** 2
        table[name] = gate.comparison(base - loss, novel) | {
            "brier": float(loss.mean()),
            "fallbacks": int((total == 0).sum()),
            "byCause": [float((base - loss)[cause == j].mean()) for j in range(3)],
        }
    return table


if __name__ == "__main__":
    torch.set_num_threads(1)
    x, ctx, y = gate.load()
    mass, context, source, cause = load()
    assert np.array_equal(ctx, context)
    validate(mass, x)
    results = {}
    for key, s in [("747", slice(0, 2048)), ("756", slice(2048, None))]:
        results[key] = score(mass[s], source[s], cause[s], y[s])
    b.decoder.print_report(
        {"run": 778, "newTargets": 0, "advance": all(v["cause"]["pass"] for v in results.values()), **results}
    )
