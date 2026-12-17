"""R1659. Score frozen observational trust updates on the signed R1044 panels."""

import json
import sys

import numpy as np
import rtm_trust_reliability as trial
import torch

b, seal = trial.b, trial.seal
score = seal.score
root = seal.root


def evaluate(items, y, phase, arms, weights, ref, counts):
    valid = np.array([e["matched"] for e in items], bool)
    assert valid.shape == (4, 32) and (valid.reshape(4, 2, 16).sum(-1) == 8).all()

    def take(v):
        return v[valid].reshape(4, 2, 8, 64)

    original = {
        k: np.array([e["predictions"][k] for e in items])
        for k in items[0]["predictions"]
    }
    values = original | arms
    assert len(original) == 17 and len(values) == 17 + 21 + 30
    assert all(
        v.shape == y.shape and v.min() >= 0 and v.max() <= 1 + 1e-12
        for v in values.values()
    )
    loss = {k: (v - y) ** 2 for k, v in values.items()}
    means = {k: float(v[valid].mean()) for k, v in loss.items()}
    for k, v in ref["brier"].items():
        assert abs(means[k] - v) < 1e-12
    for k, v in ref["rows"].items():
        assert abs(means[k] - v["brier"]) < 1e-12
    direct = list(ref["brier"]) + [
        m + "_" + a for m in trial.mix.bounds.REFERENCE for a in trial.MODES
    ]
    assert len(set(direct)) == 44
    best = min(direct, key=means.get)
    phases = take(phase)
    full = np.ones_like(phases, bool)
    stable = np.broadcast_to(np.array([False, True])[None, :, None, None], phases.shape)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(4, 32, -1)[
        ..., 0
    ]
    masks = {
        "stable": stable,
        "dynamic": ~stable,
        "novel": take(np.broadcast_to(novel[..., None], y.shape)),
    }
    masks.update({k: phases == i for i, k in enumerate(score.NAMES)})
    rows = {}
    for m in seal.MODELS:
        target = m + "_audit"
        refs = direct + ["D_" + m] + [m + "_" + k for k in trial.MODES[1:]]
        assert len(set(refs)) == 49 and target not in refs
        vs = {
            k: score.compare(take(loss[k] - loss[target]), full, counts) for k in refs
        }
        d = loss["D"] - loss[target]
        parts = {k: score.compare(take(d), mask, counts) for k, mask in masks.items()}
        wrong = float(d[~valid].mean())
        w = weights[m][valid]
        rows[m] = {
            "vs": vs,
            "groups": parts,
            "mismatch": wrong,
            "meanWeight": w.mean((0, 1)).tolist(),
            "belowStart": int((w[:, :, 0] < 0.5 - 1e-12).sum()),
            "recovered": int(
                ((w[:, :-1, 0] < 0.5 - 1e-12) & (w[:, 1:, 0] >= 0.5)).sum()
            ),
            "pass": bool(
                all(score.better(r) for r in vs.values())
                and wrong >= 0
                and parts["changedRule"]["bounds"][0] > 0
                and all(
                    r["n"] > 0 and r["gain"] >= 0
                    for k, r in parts.items()
                    if k != "unaffected"
                )
            ),
        }
    return {
        "brier": means,
        "rows": rows,
        "best": best,
        "matchedTargets": int(valid.sum() * 64),
    }


def report(lock):
    assert seal.sha(trial.PATH) == lock
    items, _, key = seal.load()
    arms = trial.parent()
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert (
            str(f["source"]) == key == trial.mix.bounds.LOCK
            and str(f["parent"]) == trial.PARENT
        )
        assert tuple(f["modes"]) == trial.MODES
        names = f["readers"].tolist()
        assert set(names) == set(seal.MODELS) | set(trial.mix.bounds.REFERENCE)
        p = f["forecasts"].reshape(6, 5, 8, 32, 64)
        w = f["weights"].reshape(6, 8, 32, 64, 3)
        assert w.min() >= 0
        np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12, rtol=0)
        for j, name in enumerate(names):
            for k, mode in enumerate(trial.MODES):
                arms[name + "_" + mode] = p[j, k]
    prior = json.loads((root / "rtm-autoresearch-1044-trial.json").read_bytes())
    ref = json.loads((root / "rtm-autoresearch-1266-mixtures.json").read_bytes())
    assert prior["commitment"] == key and ref["source"] == trial.PARENT
    pairs = []
    for e in items:
        v = e["version"]
        path = seal.target(v)
        record = prior["outcomes"][str(v)]
        assert seal.sha(path) == record["sha256"]
        arc = b.fresh.read(path)
        assert arc["publication"] == record["publication"] == trial.mix.bounds.HEAD
        pairs.append(trial.mix.bounds.trial.decode(v, e, arc, key))
    counts = score.draws()
    panels = {}
    for name, i in (("usual", 0), ("shifted", 4)):
        sl = slice(i, i + 4)
        y, phase = map(np.stack, zip(*pairs[sl], strict=True))
        values = {k: v[sl] for k, v in arms.items()}
        weights = {m: w[j, sl] for j, m in enumerate(names)}
        panels[name] = evaluate(
            items[sl], y, phase, values, weights, ref["panels"][name], counts
        )
    return {
        "run": 1659,
        "newTargets": 0,
        "archive": key,
        "source": lock,
        "primary": trial.PRIMARY,
        "panels": panels,
        "pass": all(p["rows"][trial.PRIMARY]["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))
