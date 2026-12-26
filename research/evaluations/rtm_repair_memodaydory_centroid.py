"""Replace the query state in frozen correction maps by training means."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets

META = {
    "registration": "402bf2a67fd2b433c9c2b09aee37a758b18a97bd",
    "training": "99f93d08be65ad2f120e49e1833ebc194eedac89bb6bb390c0a78e57b91966d7",
    "budget": "09608c0360319fcab62d32efb8f2a33072eddf73cf03fb9cb4be0b3a578abd1a",
    "trainingOnly": True,
    "paths": ["directX", "directZ", "rtm"],
    "modes": ["own", "global", "language"],
    "feature": "drop",
    "fraction": 0.05,
}


def partition(layout):
    if (
        layout.dtype.kind not in "iu"
        or layout.shape != (8, 4)
        or not np.array_equal(np.sort(layout.ravel()), np.arange(32))
    ):
        raise ValueError("Need a permutation of 32 pair indices")
    row = np.repeat(layout.ravel(), 2)
    return row // 4, row % 2


def predict(raw, layout, prior):
    group, lang = partition(layout)
    x, z, j, h, b = [
        np.asarray(raw[k], float) for k in ("x", "z", "pre", "norm", "base")
    ]
    basis, coef = prior["basis"], prior["coef"]
    if (
        j.ndim != 2
        or j.shape[0] != 64
        or j.shape[1] < 4
        or x.shape != (64, 2 * j.shape[1] + 1)
        or z.shape != x.shape
        or not (x[:, -1] == 1).all()
        or not (z[:, -1] == 1).all()
        or h.shape != (64,)
        or (h <= 0).any()
        or b.shape != (64,)
        or basis.shape != (8, 4, j.shape[1])
        or coef.shape != (8, 3, 2, 56, 4)
        or not all(np.isfinite(a).all() for a in (x, z, j, h, b, basis, coef))
    ):
        raise ValueError("Invalid frozen training inputs")
    moves = np.zeros((3, 3, 64, 4))
    scores = np.full((3, 3, 64), np.nan)
    for fold, frame in enumerate(basis):
        use = group != fold
        hold = ~use
        tangent = j @ frame.T
        sigma = np.linalg.norm(tangent[use]) / np.sqrt(56)
        if sigma <= 0:
            raise ValueError("Degenerate tangent scale")
        limit = META["fraction"] * sigma * h[hold]
        for path, f in enumerate((x, z, x)):
            feature = np.column_stack((f[:, : j.shape[1]], f[:, -1]))
            g = tangent[hold] / sigma if path == 2 else np.ones((8, 1))
            rank = g.shape[1]
            weight = feature[use].T @ coef[fold, path, 1, :, :rank]
            common = feature[use].mean(0)
            local = np.stack([feature[use & (lang == k)].mean(0) for k in range(2)])
            for mode, query in enumerate(
                (
                    feature[hold],
                    np.broadcast_to(common, (8, feature.shape[1])),
                    local[lang[hold]],
                )
            ):
                step = query @ weight
                scale = np.maximum(1.0, np.linalg.norm(step, axis=1) / limit)
                v = step / scale[:, None]
                moves[path, mode, hold, :rank] = v
                scores[path, mode, hold] = b[hold] + (v * g).sum(1)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Incomplete predictions")
    return {"moves": moves, "scores": scores}


def evaluate(arrays, y, layout, base):
    group, lang = partition(layout)
    s = arrays["scores"]
    if (
        y.shape != (64,)
        or y.dtype != np.bool_
        or base.shape != (64,)
        or s.shape != (3, 3, 64)
        or not np.isfinite(s).all()
    ):
        raise ValueError("Invalid panel")
    conflict = np.repeat(y[::2] != y[1::2], 2)
    np.testing.assert_array_equal(np.bincount(group[conflict], minlength=8), 4)
    pred = s > 0
    good = pred == y
    was = (base > 0) == y

    def by(codes, n):
        return np.stack([good[..., codes == i].sum(-1) for i in range(n)], axis=-1)

    types = by((~conflict).astype(int), 2)
    situations = by(group, 8)
    hits = good.sum(-1)
    fixed = (good & ~was).sum(-1)
    lost = (~good & was).sum(-1)
    np.testing.assert_array_equal(hits, was.sum() + fixed - lost)
    np.testing.assert_array_equal(hits, types.sum(-1))
    delta = abs(s - s[:, :1])
    advantage = hits[:, :1] - hits[:, 1:]
    gate = (advantage >= 2) & (types[:, :1] >= types[:, 1:]).all(-1)
    return {
        **{k: META[k] for k in ("trainingOnly", "paths", "modes", "feature")},
        "base": int(was.sum()),
        "hits": hits.tolist(),
        "corrected": fixed.tolist(),
        "harmed": lost.tolist(),
        "byType": types.tolist(),
        "languages": by(lang, 2).tolist(),
        "situations": situations.tolist(),
        "situationAdvantage": (situations[:, :1] - situations[:, 1:]).tolist(),
        "agreement": (pred == pred[:, :1]).sum(-1).tolist(),
        "meanAbsScoreChange": delta.mean(-1).tolist(),
        "maxAbsScoreChange": delta.max(-1).tolist(),
        "passes": gate.tolist(),
        "primary": bool(gate[2].all()),
    }


def run(command, folder, seal=None):
    raw = io.load(folder / "train.json", META["training"])
    prior = io.load(folder / "budget.json", META["budget"])
    layout = design(TRAIN)[1]
    path = folder / "centroid.json"
    if command == "freeze":
        io.save(
            path, META, predict(raw, layout, {k: prior[k] for k in ("basis", "coef")})
        )
        return
    if command != "verify" or not seal:
        raise ValueError("Expected a sealed capture")
    from rtm_repair_memodaydory_centroidcheck import verify

    arrays = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Mismatched registration or input")
    audit = verify(raw, layout, prior, arrays)
    if not audit["reproduced"]:
        raise ArithmeticError("Independent replay failed")
    return {
        "seal": seal,
        "audit": audit,
        "result": evaluate(arrays, targets(TRAIN)[0].ravel(), layout, raw["base"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    a = p.parse_args()
    result = run(a.command, a.folder, a.seal)
    if result is not None:
        print(json.dumps(result, allow_nan=False, sort_keys=True))
