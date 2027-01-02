"""R1680. Exact three-factor Brier attribution under the registered switches."""

import itertools
import json
import sys

import numpy as np
import rtm_trust_cause_factors as trial
import rtm_trust_cause_schedules_score as prev
import torch

seal = trial.seal
PRIMARY = "internal_C"
REF = "038afbaabe379efe9bce90ac7d69b2086fbcd9ead92b4e3451e9d6ed25d7f8a2"


def attribution(loss):
    assert len(loss) == 8
    out = np.zeros_like(loss[:3])
    for perm in itertools.permutations(range(3)):
        mask = 0
        for i in perm:
            nxt = mask | (1 << i)
            out[i] += (loss[mask] - loss[nxt]) / 6
            mask = nxt
    np.testing.assert_allclose(out.sum(0), loss[0] - loss[7], atol=1e-12, rtol=0)
    return out


def grouped(loss, phase, cut):
    seen = np.arange(64) >= np.repeat(cut, 2)[:, None]
    groups = {k: phase == i for i, k in enumerate(seal.score.NAMES)}
    groups.update(
        all=np.ones_like(phase, bool),
        hidden=~seen & np.isin(phase, [1, 2]),
        changeSeen=seen & (phase == 1),
        faultSeen=seen & (phase == 2),
    )
    shap = attribution(loss)
    out = {}
    for k, m in groups.items():
        assert m.any()
        values = loss[:, m].mean(-1)
        out[k] = {
            "n": int(m.sum()),
            "brier": dict(zip(trial.NAMES, values.tolist(), strict=True)),
            "gain": dict(zip("ACR", shap[:, m].mean(-1).tolist(), strict=True)),
            "best": trial.NAMES[values.argmin()],
        }
    return out


def evaluate(mode, p, y, phase, cut, ref):
    idx = trial.archive.MODES.index(mode)
    loss = {k: (v - y) ** 2 for k, v in p.items()}
    points = {k: grouped(v, phase, cut) for k, v in loss.items()}
    costs = {"off": loss["internal"][0]}
    for k, row in loss.items():
        stats = ref["stats"][k]
        assert abs(row[7].mean() - stats["tool"]) < 1e-10
        for j in range(1, 8):
            costs[k + "_" + trial.NAMES[j]] = row[j]
    if mode == "active":
        assert seal.sha(prev.sign.PATH) == prev.SIGN
        with np.load(prev.sign.PATH, allow_pickle=False) as f:
            for k, z in zip(f["names"], f["predictions"], strict=True):
                costs["sign_" + k] = (z[..., 1].sum(-1) - y) ** 2
    vs = {
        k: prev.adapt.study.compare(v - costs[PRIMARY], True)
        for k, v in costs.items()
        if k != PRIMARY
    }
    assert len(vs) == (129 if mode == "active" else 84)
    with np.load(trial.archive.PATH, allow_pickle=False) as f:
        names = f["names"].tolist()
        z = f["joint"][:, idx]
        off, full = [z[names.index(k)] for k in ("off", "internal")]
    a, _, r = trial.factors(off)
    c = trial.factors(full)[1]
    mass = trial.combine(a, c, r)
    cond = trial.ratio(off[..., 1], off.sum(-1))
    selected = mass[..., None] * np.stack((1 - cond, cond), -1)
    tool, stats = prev.metrics(selected, y, phase, cut)
    np.testing.assert_allclose(tool, costs[PRIMARY], atol=1e-10, rtol=0)
    assert abs(stats["cause"] - ref["stats"]["internal"]["cause"]) < 1e-10
    return {
        "stats": stats,
        "factors": points,
        "vs": vs,
        "best": min(vs, key=lambda k: vs[k]["gain"]),
        "pass": prev.gate(vs, stats, ref["stats"]["off"]),
    }


def report(lock):
    assert seal.sha(trial.PATH) == lock and seal.sha(trial.archive.PATH) == trial.LOCK
    path = seal.root / "rtm-autoresearch-1678-schedules.json"
    assert seal.sha(path) == REF
    ref = json.loads(path.read_bytes())
    assert ref["source"] == trial.LOCK
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert tuple(f["masks"]) == trial.NAMES and str(f["source"]) == trial.LOCK
        names, p, cuts = f["names"].tolist(), f["p"], f["cuts"]
    assert p.shape == (12, 8, 2, 128, 64)
    _, y, phase = prev.adapt.plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    panels = {}
    for i, mode in enumerate(trial.archive.MODES):
        values = dict(zip(names, p[:, :, i], strict=True))
        panels[mode] = evaluate(mode, values, y, phase, cuts[i], ref["panels"][mode])
    return {
        "run": 1680,
        "source": lock,
        "newTargets": 0,
        "heldTargets": 8192,
        "primary": PRIMARY,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    prev.adapt.b.decoder.print_report(report(sys.argv[1]))
