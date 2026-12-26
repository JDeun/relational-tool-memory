"""R4985. Check safety with two distinct signals against the same-size mean control."""

import argparse
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_split_game as game

bound = game.bound
REG = "7b70abf73bbbc12f849fe9a52e89da60cad2ccb3"
LOCK = "84852f2bf0bc2a63411db2755d555be84109ce4cffe418399c62ec721f5488ee"
MODES = ("separate", "mean")
LABELS = [
    f"{g}/{corner}/{a}"
    for g in bound.GROUPS
    for corner in ("00", "01", "10", "11")
    for a in ("usual", "fast")
]


def solve(b, c, keys, train, labels=LABELS):
    groups = b.shape[1]
    assert len(labels) == groups * 8 and len(set(labels)) == len(labels)
    guard = [k for k, key in enumerate(keys) if not key.endswith("/all")]
    assert len(guard) == 20
    coords = [(s, d) for s in range(groups) for d in range(8)]
    active = []
    for j, (s, d) in enumerate(coords):
        diag = c[train, s, :, d, d]
        if diag.max() > 0:
            active.append(j)
        else:
            assert not diag.any() and not b[train, s, :, d].any()
    assert active
    slopes = [
        [
            sum(F(b[n, s, k, d]) for n in train) / len(train)
            for j, (s, d) in enumerate(coords)
            if j in active
        ]
        for k in guard
    ]
    margin, u, v, lower, pivots = game.game(slopes)
    direction = [F(0)] * len(coords)
    for j, x in zip(active, v, strict=True):
        direction[j] = x
    t = F(0)
    status = "excluded" if margin < -game.LIMIT else "unresolved"
    if margin > game.LIMIT:
        status = "feasible"
        curvature = []
        for k in guard:
            z = sum(
                x * y * sum(F(c[n, g, k, i, j]) for n in train)
                for l, (g, i) in enumerate(coords)
                if (x := direction[l])
                for m, (h, j) in enumerate(coords)
                if g == h and (y := direction[m])
            ) / len(train)
            assert z >= 0
            curvature.append(z)
        t = min(
            [F(1)] + [l / (2 * q) for l, q in zip(lower, curvature, strict=True) if q]
        )
        assert all(t * l - t * t * q > 0 for l, q in zip(lower, curvature, strict=True))
    weights = np.array([float(t * x) for x in direction]).reshape(groups, 8)
    assert (
        weights.min() >= 0 and weights.reshape(groups, 4, 2).sum(-1).max() <= 1 + 1e-14
    )
    raw = np.einsum("ngki,gi->nk", b, weights) - np.einsum(
        "gi,ngkij,gj->nk", weights, c, weights
    )
    if t:
        assert raw[train].mean(0)[guard].min() > 0
        target = np.array(
            [float(t * l - t * t * q) for l, q in zip(lower, curvature, strict=True)]
        )
        assert abs(target - raw[train].mean(0)[guard]).max() < 1e-14
    else:
        assert not raw.any()
    return {
        "status": status,
        "train": train,
        "active": len(active),
        "pivots": pivots,
        "step": float(t),
        "exactStep": str(t),
        "margin": float(margin),
        "exactMargin": str(margin),
        "direction": {labels[j]: str(x) for j, x in enumerate(direction) if x},
        "guards": {keys[k]: str(x) for k, x in zip(guard, u, strict=True) if x},
        "trainMin": float(raw[train].mean(0)[guard].min()),
    }, raw


def scores(b, c, keys, labels=LABELS):
    groups = len(labels) // 8
    assert b.shape == (4, groups, 24, 8) and c.shape == (4, groups, 24, 8, 8)
    assert np.linalg.eigvalsh(c).min() > -1e-14
    pooled, _ = solve(b, c, keys, list(range(4)), labels)
    folds = []
    for j in range(4):
        pred, raw = solve(b, c, keys, [k for k in range(4) if k != j], labels)
        folds.append({**pred, "held": j, "gains": raw[j].tolist()})
    avg = np.mean([r["gains"] for r in folds], 0)
    main = np.array([k.endswith("/all") for k in keys])
    return {
        "pooled": pooled,
        "folds": folds,
        "means": avg.tolist(),
        "main": avg[main].tolist(),
        "gain": float(avg[main].mean()),
        "worst": float(avg[~main].min()),
        "losses": int((avg[~main] < 0).sum()),
        "activeFolds": sum(f["step"] > 0 for f in folds),
    }


def report(folder):
    source = bound.ROOT / "rtm-autoresearch-4980-split-game.json"
    assert bound.sha(source) == LOCK
    prev = json.loads(source.read_text())
    keys = prev["keys"]
    parent = bound.ROOT / "rtm-autoresearch-4978-split-score.json"
    assert bound.sha(parent) == bound.LOCK
    earlier = json.loads(parent.read_text())
    assert keys == earlier["keys"]
    panels = []
    files = []
    for i in range(4):
        path = folder / f"rtm-autoresearch-{4981 + i}-corners.npz"
        files.append(bound.sha(path))
        with np.load(path) as z:
            assert int(z["run"]) == 4981 + i and str(z["registration"]) == REG
            assert (
                str(z["parent"]) == earlier["inputs"][i] and z["keys"].tolist() == keys
            )
            assert tuple(z["modes"]) == MODES and tuple(z["arms"]) == bound.ARMS
            assert (
                tuple(z["groups"]) == bound.GROUPS
                and tuple(z["methods"]) == bound.METHODS
            )
            assert (
                float(z["error"]) < 1e-14
                and float(z["prefix"]) < 1e-8
                and float(z["projection"]) < 1e-14
            )
            panels.append((z["b"], z["c"]))
    linear, quad = (np.stack(blocks) for blocks in zip(*panels, strict=True))
    assert np.isfinite(linear).all() and np.isfinite(quad).all()
    data = {}
    for a, arm in enumerate(bound.ARMS):
        data[arm] = {}
        for r, mode in enumerate(MODES):
            methods = {}
            for m, label in enumerate(bound.METHODS):
                methods[label] = scores(
                    linear[:, r, :, :, a, m], quad[:, r, :, :, a, m], keys
                )
                if r and m in [2, 6, 7]:
                    assert methods[label] == data[arm]["separate"]["methods"][label]
            x = methods["internal"]
            wins = np.array(x["main"]) > np.array(
                [methods[n]["main"] for n in ("direct", "relationOff")]
            )
            data[arm][mode] = {
                "methods": methods,
                "wins": int(wins.all(0).sum()),
                "pass": bool(x["worst"] > 0 and wins.all()),
            }
    return {
        "run": 4985,
        "registration": REG,
        "keys": keys,
        "files": files,
        "reference": LOCK,
        "results": data,
    }


def test():
    keys = [f"guard/{j}" for j in range(20)] + [f"{j}/all" for j in range(4)]
    b = np.full((4, 2, 24, 8), 0.1)
    c = np.broadcast_to(np.eye(8), (4, 2, 24, 8, 8)).copy()
    b[:, :, :, 3] = 0.5
    r = scores(b, c, keys)
    assert r["activeFolds"] == 4 and r["worst"] > 0 and r["pooled"]["step"] == 0.25
    b[1, :, 0] = -10
    alt = scores(b, c, keys)
    assert alt["pooled"]["status"] == "excluded" and alt["folds"][1]["gains"][0] < 0
    for k in ("direction", "exactStep", "exactMargin"):
        assert alt["folds"][1][k] == r["folds"][1][k]
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--check", action="store_true")
    p.add_argument("--folder", type=Path, default=bound.ROOT)
    if not __debug__:
        p.error("Assertions required")
    assert test()
    args = p.parse_args()
    print(
        json.dumps(
            True if args.check else report(args.folder),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
