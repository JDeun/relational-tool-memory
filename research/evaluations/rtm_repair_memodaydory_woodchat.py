"""WOODCHAT. Verifiable controls carried through the same measurement channel."""

import json

import rtm_repair_memodaydory_brushfinch as b
import torch
from rtm_repair_memodaydory_brushfinch import l

SEEDS = range(32701001, 32701009)
MODES = (*b.MODES, "visible")
P = torch.tensor([[17, 3, 4], [3, 17, 4], [3, 3, 18]], dtype=l.D) / 24


def calibrate(ctrl):
    orientation = torch.where(ctrl[0].sum(0) >= ctrl[1].sum(0), 1, -1)
    copy = float((ctrl[2][:, 1:] * orientation[1:]).prod(1).mean()) > 0.25
    return orientation, copy


def estimate(rows, orientation, copy, style):
    aligned = [
        r * orientation / torch.tensor([0.5, 0.75, 0.75], dtype=l.D) for r in rows
    ]

    def mean(z):
        return z[:, 1:].mean()

    def fit(z):
        mu = mean(z)
        active = (
            (z[:, 0] * z[:, 1:].mean(1)).mean() if copy else z[:, 1:].prod(1).mean()
        )
        p = torch.stack(((active + mu) / 2, (active - mu) / 2, 1 - active)).clamp_min(0)
        return p / p.sum()

    separated = bool((mean(aligned[0]) - mean(aligned[1])).abs() > 0.25)
    if style == "stratified" or (style == "adaptive" and separated):
        return 0.75 * fit(aligned[0]) + 0.25 * fit(aligned[1]), separated
    return fit(torch.cat(aligned)), separated


def models(mode, g):
    pre = l.sign(torch.full((1024,), 0.5, dtype=l.D), g)
    actual = "both" if mode == "visible" else mode
    ctrl = [
        b.sample(torch.full((512,), i), g, actual, mode != "visible") for i in range(3)
    ]
    i, j = {"selection": (0, 1), "obey": (1, 1), "failure": (2, 2), "copy": (2, 2)}.get(
        mode, (0, 0)
    )
    rows = [
        b.sample(l.draw(P[a], n, g), g, actual, True) for a, n in [(i, 512), (j, 1536)]
    ]
    allrows = torch.cat(rows)
    orientation, copy = calibrate(ctrl)
    sign = 1 if float(allrows[:, 1:].prod(1).sum()) >= 0 else -1
    pred, split = estimate(rows, orientation, copy, "adaptive")
    arms = {
        "joint": pred,
        "strata": estimate(rows, orientation, copy, "stratified")[0],
        "pooled": estimate(rows, orientation, copy, "pooled")[0],
        "omit": estimate(rows, orientation, False, "adaptive")[0],
        "reference": b.estimate(rows, [0.75, 0.25], sign, [0.75, 0.75]),
        "uniform": l.UNIFORM,
        "always": l.MINUS,
        "never": l.PLUS,
        "threshold": l.MINUS if pre.mean() - allrows[:, 0].mean() >= 0.125 else l.PLUS,
    }
    return arms, orientation.tolist(), copy, split, 0.75 * P[i] + 0.25 * P[j]


def episode(mode, seed):
    g = torch.Generator().manual_seed(seed)
    arms, orient, copy, split, p = models(mode, g)
    idx = l.draw(p, 1024, g)
    obs = l.sign(l.C[idx] / 2, g)
    x = l.sign(torch.zeros((1024, 2, 3), dtype=l.D), g)
    y = x[torch.arange(len(x)), :, idx] > 0
    q = arms["joint"]
    clean = l.predict(q, obs, x)
    bad = l.predict(q, -obs, x)
    for z, ref in ((obs, clean), (-obs, bad), (obs, clean)):
        assert all(
            torch.equal(a, b) for a, b in zip(l.predict(q, z, x), ref, strict=True)
        )
        alt = l.expanded(q, z, x)
        assert torch.allclose(alt, ref[1], rtol=0, atol=1e-13) and torch.equal(
            alt > 1e-12, ref[-1]
        )
    predictions = {k: l.predict(v, obs, x)[-1] for k, v in arms.items()}
    predictions.update(direct=l.expanded(q, obs, x) > 1e-12, corrupt=bad[-1])
    return {
        "seed": seed,
        "orientation": orient,
        "copy": copy,
        "split": split,
        "truth": p.tolist(),
        "weights": {k: v.tolist() for k, v in arms.items()},
        "changed": int((clean[-1] != bad[-1]).sum()),
        "l1": {k: float((v - p).abs().sum()) for k, v in arms.items()},
        "arms": {k: l.counts(clean[-1], v, y) for k, v in predictions.items()},
    }


def study(seeds=SEEDS):
    test = {}
    for i, mode in enumerate(MODES):
        wires = [episode(mode, seed + i * 10000) for seed in seeds]
        arms = l.reduce([w["arms"] for w in wires])
        err = {k: sum(z["l1"][k] for z in wires) / len(wires) for k in wires[0]["l1"]}
        test[mode] = {
            "wires": wires,
            "arms": arms,
            "l1": err,
            "split": sum(w["split"] for w in wires),
            "copy": sum(w["copy"] for w in wires),
            "changed": sum(w["changed"] for w in wires),
        }
    checks = {
        k + "_" + a: l.wins(test[k]["arms"], a)
        for k in ("copy", "both")
        for a in ("reference", "uniform")
    }
    checks["error"] = all(test[k]["l1"]["joint"] < 0.15 for k in b.MODES)
    return {
        "test": test,
        "checks": checks,
        "passed": all(checks.values()),
        "restored": True,
        "candidate": all(l.wins(t["arms"], "direct") for t in test.values()),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
