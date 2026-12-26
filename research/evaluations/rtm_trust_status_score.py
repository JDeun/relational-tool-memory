"""R1236. Hypothetical state information, kept out of predictors and training."""

import json

import numpy as np
import rtm_trust_status as status
import torch

score, b, plan = status.score, status.b, status.plan
LOCK = "1c7e51717f0bda387948048c4eac7c5b93620937784a66c38f273dbe6fdb1536"
GROUPS = {
    "event": [0, 1, 1, 1],
    "active": [0, 1, 1, 0],
    "stage": [0, 1, 1, 2],
    "cause": [0, 1, 2, 3],
}


def apply(mass, group, truth, exact):
    label = np.asarray(group)
    agree = label == label[truth][..., None]
    scale = agree.astype(float) if exact else np.where(agree, np.exp(1.6), 1.0)
    w = np.einsum("ijtklm,ijk->ijtlm", mass, scale)
    norm = w.sum((-1, -2), keepdims=True)
    assert norm.min() > 0
    return w / norm


def report():
    doc = b.fresh.read(status.PATH)
    assert status.digest(doc) == LOCK and doc["source"] == score.LOCK
    raw, _ = status.study.inputs()
    ref = json.loads((score.root / "rtm-autoresearch-1234-fact.json").read_bytes())
    assert ref["source"] == score.LOCK
    mass = np.asarray(doc["data"])
    assert mass.shape == (128, 3, 16, 4, 4, 2)
    _, y, phase = plan.age.controls()["pairs"]
    y, phase = y.reshape(128, 64), phase.reshape(128, 64)
    actual = np.minimum(phase[:, np.array(status.CUTS) - 1], 3).astype(int)
    original = np.asarray([row["active"]["joint"] for row in raw["paths"]])
    baseline, stats = score.metrics_for(original, y, phase)
    results = {}
    losses = {}
    compare = score.earlier.prev.study.compare
    for mode, group in GROUPS.items():
        for exact in (False, True):
            name = mode + ("_exact" if exact else "_0.1")
            z = original.copy()
            z[:, 16:] = apply(mass, group, actual, exact).reshape(128, 48, 4, 2)
            assert (z[:, :, 1:3].sum((2, 3))[np.isin(phase, [1, 2])] > 0).all()
            cost, metrics = score.metrics_for(z, y, phase)
            losses[name] = cost
            delta = baseline - cost
            result = {
                "tool": compare(delta, True),
                "scores": metrics,
                "other": {
                    k: stats[k] - metrics[k] for k in ("cause", "fault", "returned")
                },
                "contributions": (delta.reshape(128, 4, 16).mean((0, 2)) / 4).tolist(),
            }
            if mode == "event":
                assert (
                    abs(result["tool"]["gain"] - ref["arms"][name]["tool"]["gain"])
                    < 1e-10
                )
            results[name] = result
    additions = {}
    for new, old in (("stage", "event"), ("stage", "active"), ("cause", "stage")):
        for tag in ("_0.1", "_exact"):
            a, c = new + tag, old + tag
            additions[a + "_over_" + c] = {
                "tool": compare(losses[c] - losses[a], True),
                "other": {
                    k: results[a]["other"][k] - results[c]["other"][k]
                    for k in results[a]["other"]
                },
            }
    return {
        "run": 1236,
        "source": LOCK,
        "pairs": 64,
        "newTargets": 0,
        "privileged": True,
        "eligible": False,
        "primary": "stage_exact",
        "counts": [np.bincount(v, minlength=4).tolist() for v in actual.T],
        "base": stats,
        "arms": results,
        "increments": additions,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
