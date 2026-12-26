"""R1300. Learn transitions from distinct training executions and shared probe evidence."""

import numpy as np
import rtm_trust_library_inputs as parent
import torch

lib, b, digest, source = parent.lib, parent.b, parent.digest, parent.source
PATH = lib.score.root / "rtm-autoresearch-1300-execution.json.gz"
MODES = ("none", "A", "B", "AB")


def logprod(p):
    assert p.min() > 0 and p.max() <= 1 + 1e-10
    return np.log(p).sum(0)


def evidence(first, obs, base, phase, y):
    # phase and outcomes are used only inside supervised training pairs.
    assert obs.shape == base.shape and phase.shape == y.shape == (2, len(obs))
    active = phase[0] == 1
    active |= phase[0] == 2
    np.testing.assert_array_equal(
        np.sort(phase[:, active], axis=0), np.tile([[1], [2]], (1, active.sum()))
    )
    np.testing.assert_array_equal(y[0, ~active], y[1, ~active])
    actual = np.where(phase[0] == 1, y[0], y[1])
    old = np.where(phase[0] == 2, y[0], y[1])

    def given(table, labels):
        return np.stack(
            [m[:, int(r) :: 2].sum(1) for m, r in zip(table, labels, strict=True)]
        )

    probe = obs.sum(-1)
    joint = given(obs, actual)
    marginal = given(base, old)
    a0, l0 = lib.atoms(first, probe, active)
    la = logprod(joint[~active]) + logprod(marginal[active])
    a1 = first * np.exp(la - la.max())
    a1 /= a1.sum()
    logB = logprod(joint[active])
    logProbe = logprod(probe[active])
    assert np.all(logB <= logProbe + 1e-10)
    return a0, a1, l0, np.exp(logB - logB.max()), logProbe, logB


def training():
    prev = b.fresh.read(lib.PATH)
    raw = b.fresh.read(parent.old.data.PATH)
    assert digest(prev) == parent.read.LOCK and digest(raw) == parent.old.SOURCE
    run = source.plan.run
    archive, key = run.published()
    _, ph, check = source.prior.teacher.pairing()
    assert key == check == prev["source"] == raw["training"]
    labels = np.array(raw["train"]["y"]).reshape(2, 2, 4, 8, 64)
    w = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    select = source.plan.select
    samples = []
    for i, v in enumerate(run.versions[:4]):
        item = archive["entries"][str(v)]
        j = 0
        with run.twins.active(v):
            for g, (init, rows, _) in enumerate(
                select.initial_states(w, item, i, [True] * 16, 1)
            ):
                if not item["matched"][g]:
                    continue
                st = select.state(init)
                first = (st.fixed + st.waiting).numpy()
                obs, base = (np.stack([r[q].numpy() for r in rows]) for q in (0, 1))
                samples.append(
                    evidence(first, obs, base, ph[0, :, i, j], labels[0, :, i, j])
                )
                j += 1
        assert j == 8
    a, u, l, v, probe, joint = map(np.stack, zip(*samples, strict=True))
    for x, k in ((a, "a"), (l, "likelihood")):
        np.testing.assert_allclose(x, prev[k], atol=1e-12, rtol=0)
    return a, u, l, v, probe, joint, prev


def logscore(a, T, probe, joint):
    w = a @ T

    def value(x):
        peak = x.max(1)
        return np.log((w * np.exp(x - peak[:, None])).sum(1)) + peak

    result = value(joint) - value(probe)
    assert result.max() <= 1e-10
    return result


def prepare():
    a, u, l, v, probe, joint, prev = training()
    p = np.array(prev["prior"])
    matrices = {}
    held = {}
    for mode in MODES:
        first = u if "A" in mode else a
        second = v if "B" in mode else l
        t, _ = lib.learn(first, second, p)
        if mode == "none":
            for k, value in t.items():
                np.testing.assert_allclose(value, prev["tables"][k], atol=1e-11, rtol=0)
        matrices[mode] = {k: t[k].tolist() for k in ("pooled", "linked", "strong")}
        folds = []
        for i in range(4):
            test = np.arange(32) // 8 == i
            tables, _ = lib.learn(first[~test], second[~test], p)
            folds.append(
                {
                    k: logscore(a[test], table, probe[test], joint[test]).tolist()
                    for k, table in tables.items()
                }
            )
        held[mode] = folds
    for m, n in (("none", "A"), ("B", "AB")):
        assert matrices[m]["pooled"] == matrices[n]["pooled"]
    return {
        "run": 1300,
        "source": parent.read.LOCK,
        "labels": parent.old.SOURCE,
        "original": u.tolist(),
        "temporary": v.tolist(),
        "tables": matrices,
        "held": held,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc))
    for k, folds in doc["held"].items():
        print(k, {n: round(float(np.mean([v[n] for v in folds])), 6) for n in folds[0]})
