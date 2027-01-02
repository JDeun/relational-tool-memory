"""Per-example oracle bounds for pre-loop Dory training tangents only."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_fit import validate
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets

META = {
    "registration": "83688c31fc55d983ac0ba5cdabfe36edcd99e8dc",
    "training": "99f93d08be65ad2f120e49e1833ebc194eedac89bb6bb390c0a78e57b91966d7",
    "cross": "ae5a5f25db2ae7894573a2dc0b8b41a78f2f418588563e6fb2840d1cab6f1bd5",
    "fraction": 0.05,
    "trainingOnly": True,
}


def limits(jac, h, group, replay=False):
    j = jac.astype(float)
    if (
        j.ndim != 2
        or j.shape[0] != 64
        or j.shape[1] < 4
        or h.shape != (64,)
        or (h <= 0).any()
        or not np.isfinite(h).all()
        or not np.isfinite(j).all()
        or group.shape != (64,)
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
    ):
        raise ValueError("Malformed training gradients")
    budget = h.astype(float) * META["fraction"]
    out = np.empty((2, 64))
    for fold in range(8):
        held = group == fold
        train = j[~held]
        if replay:
            vals, vec = np.linalg.eigh(train @ train.T)
            if vals[-4] <= 0:
                raise ValueError("Insufficient rank")
            v = np.linalg.qr(train.T @ vec[:, -4:])[0].T
        else:
            _, values, vt = np.linalg.svd(train, full_matrices=False)
            if values[3] <= values[0] * np.finfo(float).eps * max(train.shape):
                raise ValueError("Insufficient rank")
            v = vt[:4]
        g = j[held]
        for k, p in enumerate(((g @ v.T) @ v, g)):
            length = np.linalg.norm(p, axis=1)
            radius = budget[held] * length
            unit = p / np.where(length == 0, 1, length)[:, None]
            step = budget[held, None] * unit
            np.testing.assert_allclose(
                np.sum(g * step, 1), radius, atol=1e-10, rtol=1e-9
            )
            if (np.linalg.norm(step, axis=1) > budget[held] + 1e-10).any():
                raise ArithmeticError("Unattainable step")
            out[k, held] = radius
    if (out[0] > out[1] + 1e-9).any():
        raise ArithmeticError("Invalid subspace bound")
    return out


def score(b, y, radius):
    conflict = np.repeat(y[::2] != y[1::2], 2)
    hit = (b > 0) == y
    s = np.where(y, 1.0, -1.0)
    best = b + s * radius
    possible = (best > 0) == y
    fixes = possible & ~hit
    np.testing.assert_array_equal(possible.sum(1), fixes.sum(1) + hit.sum())
    return {
        "base": int(hit.sum()),
        "maxHits": possible.sum(1).tolist(),
        "maxRescued": fixes.sum(1).tolist(),
        "conflictRescued": fixes[:, conflict].sum(1).tolist(),
        "invariantRescued": fixes[:, ~conflict].sum(1).tolist(),
        "adequate": (s * best >= 2).sum(1).tolist(),
        "minMedianMax": np.quantile(radius, [0, 0.5, 1], axis=1).T.tolist(),
    }


def main(command, folder, seal=None):
    raw = io.load(folder / "train.json", META["training"])
    validate(raw)
    group = np.repeat(design(TRAIN)[1].ravel() // 4, 2)
    args = (raw["pre"], raw["norm"], group)
    file = folder / "radius.json"
    if command == "freeze":
        io.save(file, META, {"radius": limits(*args)})
        return
    if command != "verify" or any(
        json.loads(file.read_text()).get(k) != v for k, v in META.items()
    ):
        raise ValueError("Invalid capture")
    r = io.load(file, seal)["radius"]
    replay = limits(*args, replay=True)
    np.testing.assert_allclose(r, replay, rtol=1e-8, atol=1e-9)
    y = targets(TRAIN)[0].ravel()
    b = raw["base"].astype(float)
    cross = io.load(folder / "cross.json", META["cross"])["scores"][2]
    if (abs(cross - b) > r[0] + 1e-8).any():
        raise ArithmeticError("Writer exceeded its linear bound")
    result = score(b, y, r)
    for k in range(2):
        feasible = [
            any((b[i] + step > 0) == y[i] for step in (-replay[k, i], 0, replay[k, i]))
            for i in range(len(y))
        ]
        if result["maxHits"][k] != sum(feasible):
            raise ArithmeticError("Signed replay mismatch")
    result.update(
        seal=seal, verified=True, maxError=float(abs(r - replay).max()), rank=[4, 3072]
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), *sys.argv[3:])
