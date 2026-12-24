"""Cross-fit a change of cited source in the pre-answer state, training data only."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_budget import project
from rtm_repair_memodaydory_budgetfit import solve
from rtm_repair_memodaydory_centroid import partition
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets

META = {
    "registration": "1bbd97f9ff27c7d14af09f60f3ca6471ceff48e8",
    "training": "99f93d08be65ad2f120e49e1833ebc194eedac89bb6bb390c0a78e57b91966d7",
    "budget": "09608c0360319fcab62d32efb8f2a33072eddf73cf03fb9cb4be0b3a578abd1a",
    "trainingOnly": True,
    "paths": ["directX", "directZ", "rtm"],
    "features": ["difference", "centered"],
    "treatment": ["own", "zero", "negate"],
    "references": ["report", "drop"],
    "fraction": 0.05,
}


def features(u, layout, fold, centered):
    group, lang = partition(layout)
    if (
        u.ndim != 2
        or u.shape[0] != 64
        or not np.isfinite(u).all()
        or fold not in range(8)
    ):
        raise ValueError("Invalid answer state or fold")
    u = np.asarray(u, float)
    delta = u[::2] - u[1::2]
    if centered:
        centers = np.stack(
            [delta[(group[::2] != fold) & (lang[::2] == k)].mean(0) for k in range(2)]
        )
        delta = delta - centers[lang[::2]]
    length = np.linalg.norm(delta, axis=1)
    if (length <= 1e-12).any():
        raise ValueError("Cannot normalize the answer-state difference")
    signed = np.repeat(delta / length[:, None], 2, axis=0)
    signed[1::2] *= -1
    return np.column_stack([u, signed, np.ones(64)])


def predict(raw, y, layout, prior):
    group, _ = partition(layout)
    x, z, j, h, b = [
        np.asarray(raw[k], float) for k in ("x", "z", "pre", "norm", "base")
    ]
    frames = prior["basis"]
    if (
        y.shape != (64,)
        or y.dtype != np.bool_
        or j.ndim != 2
        or j.shape[0] != 64
        or j.shape[1] < 4
        or x.shape != (64, 2 * j.shape[1] + 1)
        or x.shape != z.shape
        or h.shape != (64,)
        or b.shape != (64,)
        or (h <= 0).any()
        or frames.shape != (8, 4, j.shape[1])
        or not all(np.isfinite(v).all() for v in (x, z, j, h, b, frames))
    ):
        raise ValueError("Malformed training features")
    coef = np.zeros((8, 3, 2, 56, 4))
    normal = np.zeros_like(coef)
    turns = np.zeros((8, 3, 2), np.int64)
    scores = np.full((3, 2, 3, 64), np.nan)
    scale = np.full_like(scores, np.nan)
    d = j.shape[1]
    for fold, basis in enumerate(frames):
        fit = group != fold
        held = ~fit
        np.testing.assert_allclose(basis @ basis.T, np.eye(4), atol=1e-9, rtol=0)
        sign = 2 * y[fit].astype(float) - 1
        target = 2 - sign * b[fit]
        tangent = j @ basis.T
        sigma = np.linalg.norm(tangent[fit]) / np.sqrt(56)
        if sigma <= 0:
            raise ValueError("Degenerate training tangent")
        limit = META["fraction"] * sigma * h
        for i, source in enumerate((x, z, x)):
            g = tangent / sigma if i == 2 else np.ones((64, 1))
            rank = g.shape[1]
            a = sign[:, None] * g[fit]
            for mode in range(2):
                f = features(source[:, :d], layout, fold, mode)
                design = f[fit]
                w, v, n = solve(design @ design.T, a, target, limit[fit])
                coef[fold, i, mode, :, :rank] = w
                normal[fold, i, mode, :, :rank] = v
                turns[fold, i, mode] = n
                shared = f[held, :d] @ design[:, :d].T + 1
                effect = f[held, d:-1] @ design[:, d:-1].T
                for k, multiplier in enumerate((1, 0, -1)):
                    movement = (shared + multiplier * effect) @ w
                    used, clip = project(movement, limit[held])
                    scores[i, mode, k, held] = b[held] + (used * g[held]).sum(1)
                    scale[i, mode, k, held] = clip
    if not np.isfinite(scores).all() or not np.isfinite(scale).all():
        raise ArithmeticError("Missing held rows")
    return {
        "coef": coef,
        "normal": normal,
        "iterations": turns,
        "scores": scores,
        "scale": scale,
    }


def evaluate(arrays, y, base, prior):
    s = arrays["scores"]
    prev = prior["scores"][:, :, 2]
    if (
        s.shape != (3, 2, 3, 64)
        or prev.shape != (3, 2, 64)
        or base.shape != (64,)
        or y.shape != (64,)
        or y.dtype != np.bool_
        or not all(np.isfinite(t).all() for t in (s, prev, base))
    ):
        raise ValueError("Expected paired binary scores")
    c = y[::2] != y[1::2]
    if c.sum() != 16:
        raise ValueError("Need balanced question types")
    conflict = np.repeat(c, 2)
    was = (base > 0) == y

    def compare(scores):
        correct = (scores > 0) == y
        fixed = (correct & ~was).sum(-1)
        harmed = (~correct & was).sum(-1)
        hits = correct.sum(-1)
        np.testing.assert_array_equal(hits, was.sum() + fixed - harmed)
        both = correct[..., ::2] & correct[..., 1::2]
        return {
            "hits": hits.tolist(),
            "fixed": fixed.tolist(),
            "harmed": harmed.tolist(),
            "conflict": correct[..., conflict].sum(-1).tolist(),
            "invariant": correct[..., ~conflict].sum(-1).tolist(),
            "bothConflict": both[..., c].sum(-1).tolist(),
            "bothInvariant": both[..., ~c].sum(-1).tolist(),
        }

    stats = compare(s)
    before = compare(prev)
    hits = stats["hits"][2][1][0]
    both = stats["bothConflict"][2][1]
    strongest = max(
        np.array(stats["hits"])[:2, :, 0].max(), np.array(before["hits"])[:2].max()
    )
    gates = {
        "twoMore": hits >= before["hits"][2][1] + 2,
        "moreComplete": both[0] > before["bothConflict"][2][1],
        "invariantSafe": stats["invariant"][2][1][0] >= before["invariant"][2][1],
        "allDirect": bool(hits > strongest),
        "aboveZero": both[0] > both[1],
        "aboveNegated": both[0] > both[2],
    }
    return {
        **{
            k: META[k]
            for k in ("trainingOnly", "paths", "features", "treatment", "references")
        },
        "previous": before,
        "compared": stats,
        "base": int(was.sum()),
        "agreement": ((s > 0) == (s[:, :, :1] > 0)).sum(-1).tolist(),
        "clipped": (arrays["scale"] < 1).sum(-1).tolist(),
        "gates": gates,
        "primary": all(gates.values()),
    }


def run(command, folder, seal=None):
    raw = io.load(folder / "train.json", META["training"])
    prior = io.load(folder / "budget.json", META["budget"])
    layout = design(TRAIN)[1]
    y = targets(TRAIN)[0].ravel()
    path = folder / "switch.json"
    if command == "freeze":
        io.save(path, META, predict(raw, y, layout, {"basis": prior["basis"]}))
        return
    if command != "verify" or not seal:
        raise ValueError("Sealed predictions required")
    from rtm_repair_memodaydory_switchcheck import verify

    arrays = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Unregistered experiment")
    audit = verify(raw, y, layout, prior, arrays)
    if not audit["reproduced"]:
        raise ArithmeticError("Verification failed")
    return {
        "seal": seal,
        "audit": audit,
        "result": evaluate(arrays, y, raw["base"], prior),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    args = p.parse_args()
    result = run(args.command, args.folder, args.seal)
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
