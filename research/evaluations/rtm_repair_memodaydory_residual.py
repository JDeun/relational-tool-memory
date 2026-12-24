"""Residual amplification with a frozen base and two paired source choices."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_compactscore import archives

REG = "1bf5e8286a2e6f2cc51197738a04c101c5b016d0"
PRIOR = "9ae16485e0637f2604d5c62ddceacd9557e81ae6d4164fcabed71c5aad952764"
ARMS = ["enhancedDirectX", "enhancedDirectZ", "outputRTM"]
ROWS = ["prior", "standard", "compact"]


def amplify(scores):
    """Keep each endpoint's own base. Reverse only the correction of the other endpoint."""
    if (
        scores.shape != (4, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected four finite FP32 paths with paired endpoints")
    base, x, z, rtm = scores.astype(np.float64)
    d = np.stack((x, z, rtm))
    e = d - base
    return d + 0.5 * (e - e[..., ::-1])


def inputs(folder, digest, prior):
    compact, previous = archives(folder, digest, prior, PRIOR)
    original, paired = previous["scores"], compact["scores"]
    if original.shape != (7, 8, 4, 2) or paired.shape != (2, 4, 8, 4, 2):
        raise ValueError("Unexpected inputs")
    return original, paired


def metadata(digest):
    return {
        "registration": REG,
        "sources": [PRIOR, digest],
        "arms": ARMS,
        "rows": ROWS,
        "layout": "Input capture, arm, batch, pair, source. The third arm modifies output only. No extra physical measurements.",
    }


def freeze(folder, digest, prior):
    original, paired = inputs(folder, digest, prior)
    out = np.stack([amplify(x) for x in (original[:4], *paired)])
    io.save(folder / "residual.json", metadata(digest), {"scores": out})


def evaluate(original, paired, amended, design):
    constant, flip, layout = design
    if (
        amended.shape != (3, 3, 8, 4, 2)
        or amended.dtype != np.float64
        or not np.isfinite(amended).all()
    ):
        raise ValueError("Invalid residual margins")
    physical = original[4:7].astype(np.float64)
    values = np.stack((original[:4], *paired)).astype(np.float64)
    ordered = layout // 4
    is_conflict = layout // 2 % 2 == 0
    yes = np.where(
        is_conflict[..., None],
        np.arange(2) == flip[ordered, 0, None],
        constant[ordered, None] == 0,
    )
    right = (amended > 0) == yes
    plain = (values[:, 1:] > 0) == yes

    def count(x):
        return x.sum((-3, -2, -1))

    def parts(x):
        return np.stack(
            [count(x & m[..., None]) for m in (is_conflict, ~is_conflict)], axis=-1
        )

    def maximum(x):
        return np.max(np.abs(x), axis=(-3, -2, -1))

    error = maximum(amended - physical)
    flips = count((amended > 0) != (physical > 0))
    step = maximum(np.diff(amended, axis=0))
    delta = maximum(np.diff(values, axis=0))
    limit = 2 * delta[:, 1:] + delta[:, :1]
    if (step > limit + 1e-12).any():
        raise ValueError("Residual error exceeds triangle bound")
    matching = ((error[:, :2] <= 0.002) & (flips[:, :2] == 0)).all(0)
    return {
        "hits": count(right),
        "byType": parts(right),
        "priorEnhanced": count((physical > 0) == yes),
        "corrected": parts(right & ~plain),
        "harmed": parts(plain & ~right),
        "maxError": error,
        "flips": flips,
        "nearZero": count(abs(amended) <= 0.002),
        "stepError": step,
        "stepFlips": count(np.diff(amended > 0, axis=0)),
        "bound": limit,
        "matchedDirect": matching,
    }


def report(folder, digest, prior, seal, verify):
    old, current = inputs(folder, digest, prior)
    path = folder / "residual.json"
    raw = io.load(path, seal)["scores"]
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in metadata(digest).items()):
        raise ValueError("Wrong source, row or arm")
    if verify:
        from rtm_repair_memodaydory_residualcheck import check

        saved = json.loads((folder / "residual-scores.json").read_text())
        if saved["seal"] != seal:
            raise ValueError("Wrong residual seal")
        return check(old, current, raw, saved["metrics"])
    from rtm_repair_memodaydory_pair import design

    metrics = evaluate(old, current, raw, design())
    return {
        "seal": seal,
        "rows": ROWS,
        "arms": ARMS,
        "layout": "Capture then arm. By type, corrected and harmed split conflict/invariant vs corresponding plain path. Max error and flips relative to the three measured enhanced paths. Near zero includes +/-0.002. Step rows compare adjacent captures.",
        "metrics": {k: v.tolist() for k, v in metrics.items()},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["freeze", "score", "verify"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("digest")
    ap.add_argument("prior", type=Path)
    ap.add_argument("seal", nargs="?")
    a = ap.parse_args()
    if a.action == "freeze":
        freeze(a.folder, a.digest, a.prior)
    elif a.seal is None:
        ap.error("Supply the residual seal after confirming the remote commit")
    else:
        print(
            json.dumps(
                report(a.folder, a.digest, a.prior, a.seal, a.action == "verify"),
                sort_keys=True,
                allow_nan=False,
            )
        )
