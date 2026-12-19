"""R1905. Average losses across all delivery masks before paired history resampling."""

import json
import sys

import numpy as np
import rtm_carry_delivery_mixture as run
import rtm_carry_reversals_score as prior
import torch

tree = run.tree
CASES = (
    "original",
    "burst",
    "scattered",
    "all",
    "iid20",
    "persistent",
    "iid10",
    "mixture",
)
PROTECT = ("change", "fault", "returnedRule", "returnedFault", "novel")


def load(lock):
    assert tree.sha(run.PATH) == lock and tree.sha(tree.PATH) == run.LOCK
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(tree.PATH, allow_pickle=False) as ref,
    ):
        doc = {k: f[k] for k in f.files}
        run.verify(doc)
        for k in ("steps", "original", "offsets"):
            np.testing.assert_array_equal(doc[k], ref[k])
    return doc


def scenarios():
    ids = tree.prior.FLIPS @ (2 ** np.arange(8))
    q = run.priors()
    w = np.vstack([np.eye(256)[ids], q[[3, 4, 2, 7]]])
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-14, rtol=0)
    return w


def losses(doc, y):
    q = scenarios()
    data = doc["predictions"]
    values = np.empty((len(CASES), len(run.NAMES), 384, 64))
    for j, (seq, outcome) in enumerate(
        zip(doc["steps"], y.reshape(384, 64), strict=True)
    ):
        idx = run.indices(seq, doc["offsets"][j], doc["original"][j])
        risk = (data[:, idx] - outcome) ** 2
        values[:, :, j, :] = np.einsum("ci,ait->cat", q, risk, optimize=True)
    np.testing.assert_allclose(
        values[-1], 0.5 * values[0] + 0.25 * (values[4] + values[5]), atol=1e-12, rtol=0
    )
    return values.reshape(len(CASES), len(run.NAMES), 3, 128, 64)


def masks(doc, matched, phase, novel):
    steps = doc["steps"].reshape(3, 128, 8)
    t = np.arange(64)
    shape = phase.shape
    checks = (steps[..., None] == t).any(-2)
    out = {
        "all": np.ones(shape, bool),
        "check": checks,
        "other": ~checks,
        "during": (t >= steps[..., 2:3]) & (t < steps[..., 5:6]),
        "after": t >= steps[..., 5:6],
        "novel": np.broadcast_to(novel[..., None], shape),
    }
    for j, k in enumerate(PROTECT[:4], 1):
        out[k] = matched[..., None] & (phase == j)
    assert checks.sum() == 3072
    return out


def report(lock):
    doc = load(lock)
    _, _, matched, y, phase, novel = prior.prev.source.direct.load()
    groups = masks(doc, matched, phase, novel)
    draws = prior.prev.paired.draws()
    rows = {}
    for case, risk in zip(CASES, losses(doc, y), strict=True):
        effects = {}
        for k, v in zip(run.NAMES[:-1], risk[:-1], strict=True):
            d = v - risk[-1]
            effects[k] = {
                s: prior.prev.paired.estimate(d, draws, m)
                for s, m in groups.items()
                if case in ("burst", "mixture") or s == "all" or k == "iid10"
            }
            effects[k]["panels"] = d.mean((1, 2)).tolist()
        rows[case] = {
            "brier": dict(zip(run.NAMES, risk.mean((1, 2, 3)).tolist(), strict=True)),
            "effects": effects,
        }
    main = rows["mixture"]["effects"]
    gains = main["iid10"]
    predicted = (
        0 < gains["all"]["mean"] < rows["persistent"]["effects"]["iid10"]["all"]["mean"]
        and min(gains["panels"]) < 0.0005
    )
    gates = {
        "panels": min(min(v["panels"]) for v in main.values()) >= 0.0005,
        "paired": all(v["all"]["bounds"][0] > 0 for v in main.values()),
        "original": rows["original"]["effects"]["accept"]["all"]["mean"] >= -0.0005,
        "protected": all(gains[k]["mean"] >= 0 for k in PROTECT),
    }
    return {
        "run": 1905,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "heldTargets": int(y.size),
        "rows": rows,
        "predictionMet": predicted,
        "gates": gates,
        "pass": all(gates.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
