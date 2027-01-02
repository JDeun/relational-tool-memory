"""Blinded leave-one-situation-out study of bounded Dory corrections."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_budgetfit import solve
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets

REG = "fee7451801db5dd138948c2e4e64e32e3814ec02"
META = {
    "registration": REG,
    "training": "99f93d08be65ad2f120e49e1833ebc194eedac89bb6bb390c0a78e57b91966d7",
    "prior": "ae5a5f25db2ae7894573a2dc0b8b41a78f2f418588563e6fb2840d1cab6f1bd5",
    "radius": "5e9ab45f4a4c3216c2691bb87057f2146eb8433943aa5d19b31931aa7dd4f666",
    "paths": ["directX", "directZ", "rtm"],
    "features": ["plain", "drop"],
    "conditions": ["previous", "post", "constrained"],
    "folds": 8,
    "fraction": 0.05,
    "trainingOnly": True,
}


def data(folder):
    from rtm_repair_memodaydory_mistake_fit import validate

    raw = io.load(folder / "train.json", META["training"])
    validate(raw)
    prior = io.load(folder / "cross.json", META["prior"])
    y = targets(TRAIN)[0].astype(float).ravel()
    group = np.repeat(design(TRAIN)[1].ravel() // 4, 2)
    return raw, y, group, prior


def project(v, limit):
    scale = np.minimum(1, limit / np.maximum(np.linalg.norm(v, axis=1), 1e-12))
    return v * scale[:, None], scale


def predict(raw, y, group, prior):
    """The prior is already cross-fitted. It never enters a constrained fit."""
    if (
        y.shape != (64,)
        or not np.isin(y, (0, 1)).all()
        or group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or not np.array_equal(group[::2], group[1::2])
    ):
        raise ValueError("Expected eight groups of four pairs")
    x, z, j, h, b = (
        np.asarray(raw[k], float) for k in ("x", "z", "pre", "norm", "base")
    )
    if (
        j.ndim != 2
        or j.shape[0] != 64
        or j.shape[1] < 4
        or x.shape != (64, 2 * j.shape[1] + 1)
        or z.shape != x.shape
        or h.shape != (64,)
        or b.shape != (64,)
        or (h <= 0).any()
        or not all(np.isfinite(t).all() for t in (x, z, j, h, b))
    ):
        raise ValueError("Invalid training inputs")
    coef = np.zeros((8, 3, 2, 56, 4))
    normal = np.zeros_like(coef)
    iterations = np.zeros((8, 3, 2), np.int64)
    basis = np.empty((8, 4, j.shape[1]))
    scores = np.full((3, 2, 3, 64), np.nan)
    scale = np.full_like(scores, np.nan)
    scores[:, :, 0] = prior["scores"][:, [0, 2]]
    scale[:, :, 0] = prior["scale"][:, [0, 2]]
    scores[2, :, 1] = scores[2, :, 0]
    scale[2, :, 1] = scale[2, :, 0]
    for fold in range(8):
        train = group != fold
        hold = ~train
        sign = 2 * y[train].astype(float) - 1
        t = 2 - sign * b[train]
        jac = j[train]
        eig, v = np.linalg.eigh(jac @ jac.T)
        if eig[-4] <= np.finfo(float).eps * eig[-1]:
            raise ValueError("Insufficient gradient rank")
        frame = (v[:, -4:].T @ jac) / np.sqrt(eig[-4:, None])
        np.testing.assert_allclose(frame @ frame.T, np.eye(4), atol=1e-9, rtol=0)
        basis[fold] = frame
        sigma = np.sqrt(eig[-4:].sum() / len(jac))
        limit = META["fraction"] * sigma * h
        for i, f in enumerate((x, z, x)):
            g = j @ frame.T / sigma if i == 2 else np.ones((64, 1))
            a = sign[:, None] * g[train]
            rank = g.shape[1]
            for mode in range(2):
                if i != 2:
                    post = (scores[i, mode, 0, hold] - b[hold])[:, None]
                    capped, rate = project(post, limit[hold])
                    scores[i, mode, 1, hold] = b[hold] + capped[:, 0]
                    scale[i, mode, 1, hold] = rate
                feature = (
                    f if mode == 0 else np.column_stack([f[:, : j.shape[1]], f[:, -1]])
                )
                design = feature[train]
                c, dual, n = solve(design @ design.T, a, t, limit[train])
                coef[fold, i, mode, :, :rank] = c
                normal[fold, i, mode, :, :rank] = dual
                iterations[fold, i, mode] = n
                raw_move = (feature[hold] @ design.T) @ c
                used, rate = project(raw_move, limit[hold])
                scores[i, mode, 2, hold] = b[hold] + np.sum(g[hold] * used, axis=1)
                scale[i, mode, 2, hold] = rate
    arrays = {
        "scores": scores,
        "scale": scale,
        "basis": basis,
        "coef": coef,
        "normal": normal,
        "iterations": iterations,
    }
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Incomplete predictions")
    return arrays


def evaluate(base, y, arrays):
    s = arrays["scores"]
    if s.shape != (3, 2, 3, 64) or not np.isfinite(s).all():
        raise ValueError("Invalid capture")
    old = (base > 0) == y
    good = (s > 0) == y
    conflict = np.repeat(y[::2] != y[1::2], 2)

    def count(a):
        return a.sum(-1)

    hits = count(good)
    c = count(good[..., conflict])
    f = count(good[..., ~conflict])
    recovered = count(good & ~old)
    damaged = count(~good & old)
    np.testing.assert_array_equal(hits, recovered + old.sum() - damaged)
    np.testing.assert_array_equal(hits, c + f)
    loss = np.square(np.maximum(2 - s * (2 * y.astype(float) - 1), 0)).mean(-1)
    cand = (2, 0, 2)
    prior = (2, 0, 0)
    gates = {
        "plusTwo": hits[cand] >= hits[prior] + 2,
        "bothTypes": c[cand] >= c[prior] and f[cand] >= f[prior],
        "lowerLoss": loss[cand] < loss[prior],
        "aboveDrop": hits[cand] > hits[2, 1, 2],
        "aboveBase": hits[cand] > old.sum(),
    }
    return {
        **{k: META[k] for k in ("paths", "features", "conditions", "trainingOnly")},
        "base": int(old.sum()),
        "hits": hits.tolist(),
        "conflict": c.tolist(),
        "invariant": f.tolist(),
        "rescued": recovered.tolist(),
        "harmed": damaged.tolist(),
        "hinge": loss.tolist(),
        "clipped": count(arrays["scale"] < 1).tolist(),
        "gates": {k: bool(v) for k, v in gates.items()},
        "screen": all(gates.values()),
        "aboveEveryDirect": bool(hits[cand] > hits[:2].max()),
    }


def run(command, folder, seal=None):
    raw, y, group, prior = data(folder)
    file = folder / "budget.json"
    if command == "freeze":
        io.save(file, META, predict(raw, y, group, prior))
        return
    if command != "verify" or not seal:
        raise ValueError("Verification requires a sealed archive")
    arrays = io.load(file, seal)
    info = json.loads(file.read_text())
    if any(info.get(k) != v for k, v in META.items()):
        raise ValueError("Source or protocol mismatch")
    from rtm_repair_memodaydory_budgetcheck import check

    audit = check(raw, y, group, arrays, prior)
    if not audit["reproduced"]:
        raise ArithmeticError("Failed independent replay")
    r = io.load(folder / "radius.json", META["radius"])["radius"][0]
    if (abs(arrays["scores"][2] - raw["base"]) > r + 1e-8).any():
        raise ArithmeticError("Write outside the rank-four bound")
    return {"seal": seal, "audit": audit, "result": evaluate(raw["base"], y, arrays)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    a = p.parse_args()
    result = run(a.command, a.folder, a.seal)
    if result is not None:
        print(json.dumps(result, allow_nan=False, sort_keys=True))
