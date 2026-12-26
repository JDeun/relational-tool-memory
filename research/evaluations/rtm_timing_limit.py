"""R1115. Bound model-implied Brier regret under every supported latent cause."""

import argparse
from pathlib import Path

import numpy as np
import rtm_timing_score as score
import torch

trial, b, digest = score.trial, score.b, score.digest
PATH = trial.archive(1115)
EPS = 0.0005


def limit(law, proposal):
    assert law.shape == proposal.shape + (3, 2)
    assert law.min() >= 0 and 0 <= proposal.min() <= proposal.max() <= 1
    np.testing.assert_allclose(law.sum((-1, -2)), 1, rtol=0, atol=1e-10)
    mass = law.sum(-1)
    center = law[..., 1].sum(-1)
    q = np.divide(law[..., 1], mass, out=np.zeros_like(mass), where=mass > 0)
    diff = np.where(mass > 0, center[..., None] - q, 0)
    d = proposal - center
    s = np.sign(d)
    h = np.maximum(0, (diff * s[..., None]).max(-1))

    def project(r):
        radius = EPS / (np.sqrt(r * r + EPS) + r)
        return center + np.clip(d, -radius, radius)

    pred = project(h)
    step = pred - center
    regret = step[..., None] ** 2 + 2 * step[..., None] * diff
    assert regret.max() <= EPS + 1e-12
    changed = abs(pred - proposal) > 1e-12
    np.testing.assert_allclose(regret.max(-1)[changed], EPS, atol=1e-12, rtol=0)
    outputs = {
        "direction": pred,
        "absolute": project(abs(diff).max(-1)),
        "flat": project(0.0),
    }
    assert all(0 <= v.min() <= v.max() <= 1 for v in outputs.values())
    checks = {
        "count": int(changed.sum()),
        "maxConditionalRegret": float(regret.max()),
        "rawMeanStep": float(abs(d).mean()),
        "meanStep": float(abs(step).mean()),
        "meanReduction": float(abs(pred - proposal).mean()),
    }
    return outputs, checks


def prepare():
    _, x = trial.read()
    law = x.numpy().reshape(*trial.replay.shape, 3, 2)
    center = law[..., 1].sum(-1)
    outputs, checks = {}, {}
    for run, key in score.LOCKS.items():
        doc = b.fresh.read(trial.archive(run))
        assert digest(doc) == key
        for name, v in doc["predictions"].items():
            if not name.endswith("_both"):
                continue
            k = f"r{run}_{name}"
            p = np.asarray(v)
            limited, checks[k] = limit(law, p)
            flipped, _ = limit(law[..., ::-1], 1 - p)
            rotated, _ = limit(np.roll(law, 1, -2), p)
            for mode, a in limited.items():
                np.testing.assert_allclose(a + flipped[mode], 1, atol=1e-10, rtol=0)
                np.testing.assert_allclose(a, rotated[mode], atol=1e-10, rtol=0)
                outputs[k + "_" + mode] = a.tolist()
    assert len(outputs) == 21
    for a in limit(law, center)[0].values():
        np.testing.assert_array_equal(a, center)
    return {
        "run": 1115,
        "epsilon": EPS,
        "source": trial.TRAIN,
        "locks": {str(k): v for k, v in score.LOCKS.items()},
        "checks": checks,
        "predictions": outputs,
    }


def report(folder, key):
    doc = b.fresh.read(PATH)
    assert digest(doc) == key and doc == prepare()
    docs, shared, carried, per_model, _, items = score.inputs(folder)
    rows = {}
    for m in [None, *trial.replay.models]:
        controls = score.controls_for(shared, carried, per_model, docs, 1113, m)
        score.include(controls, score.select(doc["predictions"], m))
        for k, check in doc["checks"].items():
            if k not in controls or (m is not None and m not in k):
                continue
            row = score.compare(controls, k + "_direction", *items)
            if m:
                assert docs[1112]["proofs"][m]["valid"]
            rows[k] = row | check
    assert len(rows) == 7
    return {
        "run": 1115,
        "forecasts": key,
        "rows": rows,
        "heldTargets": 24576,
        "newTargets": 0,
        "allModelsPass": all(
            rows[f"r1112_{m}_both"]["pass"] for m in trial.replay.models
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--lock", action="store_true")
    group.add_argument("--digest")
    args = parser.parse_args()
    if args.lock:
        assert not PATH.exists()
        doc = prepare()
        b.fresh.write(PATH, doc)
        print(digest(doc), {k: v["count"] for k, v in doc["checks"].items()})
    else:
        assert args.folder
        b.decoder.print_report(report(args.folder, args.digest))
