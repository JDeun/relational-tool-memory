"""R1771–72. Compare state-gated reads and bound every three-way selector."""

import json
import sys

import numpy as np
import rtm_trust_cause_agreement as trial
import torch

fit, reader = trial.fit, trial.reader
audit = trial.prev.limit.audit
REF = "b71c81b269b1775ca06f54093a27dd3812ab7b54416bb7eb708f003984fe40b6"


def costs(p, y, m):
    return (
        fit.expected(torch.from_numpy(p.reshape(2, -1)), torch.from_numpy(y.ravel()), m)
        .numpy()
        .reshape(y.shape)
    )


def ceilings(p, y, a, m):
    # A binary outcome makes the same endpoint optimal at every convex path weight.
    assert np.isin(y, [0, 1]).all() and 0 <= a.min() <= a.max() <= 1
    single = np.stack([costs(v, y, m) for v in p]).min(0)
    best = np.where(y == 1, p.max(0), p.min(0))
    pair = costs(best, y, m)
    brute = np.ones_like(a)
    for x in p[:, 0]:
        for z in p[:, 1]:
            loss = (x[..., None] + a * (z - x)[..., None] - y[..., None]) ** 2
            brute = np.minimum(brute, loss)
    np.testing.assert_allclose(pair, brute @ fit.early.MASS, rtol=0, atol=1e-12)
    assert (pair <= single + 1e-12).all()
    return single, pair


def report(lock):
    path = reader.root / "rtm-autoresearch-1769-balanced.json"
    assert reader.sha(path) == REF and reader.sha(trial.PATH) == lock
    prior = json.loads(path.read_bytes())
    doc = trial.prepare()
    with np.load(trial.PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    _, index, y, valid, groups, states = audit.timing.inputs()
    items, data = reader.inputs()
    phase = []
    for item in items["entries"]:
        arc = reader.panel.b.fresh.read(fit.grade.audit.seal.target(item["version"]))
        phase.append(fit.grade.audit.trial.decode(item, arc, groups[0][1]["seal"])[1])
    phase = np.stack(phase).reshape(y.shape)
    novel = np.array([e["data"]["novel"] for e in items["entries"]], bool).reshape(
        256, -1
    )[:, 0]
    actions = groups[1][2]["direct"]
    with np.load(fit.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(actions, f["heldMask"])
    a = fit.coefficients(index, data[2], actions)
    m = fit.moments(a)
    result = {}
    for mode, values in zip(trial.MODES, doc["prob"], strict=True):
        for k, v in zip(fit.ARMS, values, strict=True):
            result[k if mode == "agree" else mode + "_" + k] = costs(v, y, m)
    assert len(result) == 40
    off, p, q, d = trial.sources()
    result["old"] = costs(p[0], y, m)
    result["balanced"] = costs(q[0], y, m)
    single, pair = ceilings(np.stack([off, p[0], q[0]]), y, a, m)
    panels = audit.grade(
        result, valid, phase, novel, groups[1][1]["panels"], states["3"]
    )
    counts = audit.study.trial.grade.prev.previous.old.earlier.score.draws()
    for name, start in (("usual", 0), ("shifted", 128)):
        panel = panels[name]
        idx = np.flatnonzero(valid[start : start + 128]) + start

        def take(x, idx=idx):
            return x[idx].reshape(4, 2, 8, 64)

        b = panel["brier"]
        before = prior["panels"][name]
        assert abs(b["old"] - before["brier"]["previous"]) < 1e-12
        assert abs(b["balanced"] - before["brier"]["internal"]) < 1e-12
        gap = before["brier"]["internal"] - b["internal"]
        panel["vs1766"] = {k: v + gap for k, v in before["vs1766"].items()}
        panel["vs1769"] = {k: v - b["internal"] for k, v in before["brier"].items()}
        panel["pass"] = (
            panel["pass"]
            and min([*panel["vs1766"].values(), *panel["vs1769"].values()]) >= 0.0005
        )
        panel["ceiling"] = {
            k: {
                "single": b[k] - float(take(single).mean()),
                "pair": b[k] - float(take(pair).mean()),
            }
            for k in ("direct", "no_episode")
        }
        panel["vsPriorByPhase"] = {
            k: {
                g: audit.score.compare(
                    take(result[k] - result["internal"]), take(phase == j), counts
                )
                for j, g in enumerate(audit.score.NAMES)
            }
            for k in ("old", "balanced")
        }
        panel["choicesByHypotheticalResponse"] = [
            np.bincount(arm[idx].ravel(), minlength=3).tolist() for arm in d[0]
        ]
    return {
        "runs": [1771, 1772],
        "newTargets": 0,
        "source": lock,
        "prior": REF,
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
        "exploratory": True,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
