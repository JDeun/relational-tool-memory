"""Distinguish a shifted scalar from the downstream conditional MLP response."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_orbit_study as study

REG = "548267c6dd954b714bd06796929ebff556d78051"


def decompose(base, step, actual, w, truth):
    if (
        base.ndim != 3
        or base.shape[:2] != (8, 8)
        or not base.shape[-1]
        or w.shape != (base.shape[-1],)
        or w.dtype != np.float64
        or not np.isfinite(w).all()
        or not all(
            x.shape == base.shape and x.dtype == np.float32 and np.isfinite(x).all()
            for x in (base, step, actual)
        )
        or truth.shape != (8, 8)
        or truth.dtype != np.bool_
    ):
        raise ValueError("Expected matching endpoint states and a fixed FP64 readout")
    z = base.astype(float) @ w
    linear = step.astype(float) @ w
    observed = actual.astype(float) @ w
    virtual = z + linear
    extra = observed - virtual
    mask = np.any(step != 0, axis=2)
    hit = (observed > 0) == truth
    would = (virtual > 0) == truth
    direction = extra * np.where(truth, 1.0, -1.0)
    valid = mask & (virtual != 0)
    ratio = abs(extra[valid] / virtual[valid])
    return {
        "written": int(mask.sum()),
        "changed": int((hit != would).sum()),
        "gains": int((hit & ~would).sum()),
        "losses": int((~hit & would).sum()),
        "toward": int((direction[mask] > 0).sum()),
        "away": int((direction[mask] < 0).sum()),
        "zero": int((direction[mask] == 0).sum()),
        "zeroBoundary": int((mask & ~valid).sum()),
        "ratioMedian": float(np.median(ratio)) if ratio.size else None,
        "ratioMax": float(ratio.max()) if ratio.size else None,
        "direct": z.tolist(),
        "linear": linear.tolist(),
        "nonlinear": extra.tolist(),
        "observed": observed.tolist(),
    }, (z > 0, virtual > 0, observed > 0)


def strength(a, truth, prior):
    effect = truth[:, 1::2] != truth[:, ::2]
    old = prior[:, 1::2] != prior[:, ::2]
    if not np.array_equal(a[:, ::2], a[:, 1::2]) or not ((a >= 0) & (a <= 1)).all():
        raise ValueError("Inconsistent effect probabilities")
    return {
        name: float(np.mean((estimate - effect.astype(float)) ** 2))
        for name, estimate in (
            ("learned", a[:, ::2]),
            ("zero", 0.0),
            ("half", 0.5),
            ("one", 1.0),
            ("history", old),
        )
    }


def analyze(folder, seal, target, score_seal):
    path = folder / "audit-scores.json"
    if study.io.sha(path) != score_seal:
        raise ValueError("Complete the primary comparison first")
    audit = json.loads(path.read_text())
    if audit["predictions"] != seal or audit["targets"] != target:
        raise ValueError("Conflicting raw data")
    data, panel, policy, arms = study.restore(folder, seal)
    observed = study.train.calls.load(
        folder / "targets.json", target, True, policy["pick"]
    )
    y = study.train.physical(observed, 1)
    _, heads = study.maps(folder)
    result, bits = decompose(
        data["erase"], data["delta"], data["positive"], heads["read"][0], y
    )
    for bit, name in zip(bits, ("erase", "virtual", "positive"), strict=True):
        study.same(bit, arms[name], name)
    return {
        "registration": REG,
        "primary": score_seal,
        "errors": strength(data["a"], y, panel["e"] > 0),
        "contribution": result,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            analyze(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )
