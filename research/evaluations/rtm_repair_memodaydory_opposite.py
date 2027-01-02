"""Decompose opposing interventions without treating score edits as model calls."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_parity as paired

REG = "351171f783f83af9092bb7fc9a75a63159c4667a"
PARTS = ("oddContrast", "oddCommon", "evenContrast", "evenCommon")
GRID = ("linear", "rms", "quadratic")
META = {
    "registration": REG,
    "readouts": list(GRID),
    "directions": ["off", "forward", "reverse"],
    "components": list(PARTS),
    "pairs": 784,
}
# Previous decomposition order was common, contrast within each parity.
ORDER = (1, 0, 3, 2)
MASKS = [sum(((m >> k) & 1) << j for k, j in enumerate(ORDER)) for m in range(16)]


def _args(row):
    base, positive, negative = map(tuple, row.tolist())
    return base, positive, negative, base


def decompose(scores):
    """Set the reference of the prior four-part analysis to the unedited path."""
    if (
        type(scores) is not np.ndarray
        or scores.dtype != np.float32
        or scores.ndim != 3
        or scores.shape[1:] != (3, 2)
        or not len(scores)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite FP32 paired scores in three directions")
    n = len(scores)
    parts = np.empty((n, 4), np.float64)
    votes = np.empty((n, 16, 2), np.bool_)
    reachable = np.empty((n, 2), np.bool_)
    for i, row in enumerate(scores):
        args = _args(row)
        start, terms = paired._parts(*args)
        denominator = 4 * max(v.as_integer_ratio()[1] for pair in args for v in pair)
        parts[i] = [terms[k][0] / denominator for k in ORDER]
        votes[i] = np.asarray(paired.decisions(*args))[MASKS]
        for j, (left, right) in enumerate(args[1:3]):
            reachable[i, j] = ((left > 0) != (right > 0)) or (
                (left > 0) == (sum(start) > 0)
            )
    for m, j in ((0, 0), (15, 1)):
        np.testing.assert_array_equal(votes[:, m], scores[:, j] > 0)
    return parts, votes, reachable


def credit(scores, yes):
    """Use the exact subset weights in the previous matched-score audit."""
    if (
        type(yes) is not np.ndarray
        or yes.dtype != np.bool_
        or yes.shape != (len(scores), 2)
    ):
        raise ValueError("Expected one target per row")
    out = np.empty((len(yes), 4, 2), np.int64)
    for i, row in enumerate(scores):
        counts = paired.decompose(*_args(row), tuple(yes[i].tolist()))
        net = np.subtract(counts["fixed"], counts["lost"], dtype=np.int64)
        out[i] = net[list(ORDER)]
    return out


def capture(folder):
    grid = np.array(
        list(itertools.product(range(-3, 4), (-1, 1), (0, 2), repeat=2)), np.int64
    ).reshape(784, 2, 3)
    x = grid.astype(np.float64)
    x[..., 0] /= 64
    offset = (
        np.array([0, 1, -1])[:, None, None]
        * np.array([1, -1])[:, None]
        * np.array([1, 1, 0])
        / 64
    )
    a, b, c = (x[:, None] + offset).transpose(3, 0, 1, 2)
    rms = np.sqrt((a * a + b * b + c * c) / 3 + 2**-10)
    scores = np.stack([a, a / rms, a + b * b - 1]).astype(np.float32)
    parts, votes, reachable = map(
        np.stack, zip(*(decompose(s) for s in scores), strict=True)
    )
    io.save(
        folder / "opposite.json",
        META,
        {
            "grid": grid,
            "scores": scores,
            "parts": parts,
            "votes": votes,
            "reachable": reachable,
        },
    )


def summary(scores, parts, votes, reachable):
    # Never cancel already-rounded FP64 components to classify exact zeros.
    common = contrast = 0
    for row in scores:
        _, terms = paired._parts(*_args(row))
        common += int(terms[0][0] + terms[2][0] != 0)
        contrast += int(terms[1][0] + terms[3][0] != 0)
    changed = votes[:, 15] != votes[:, 0]
    tied = (scores[:, 1:] == 0).any(-1)
    return {
        "pairs": len(scores),
        "impossible": (~reachable).sum(0).tolist(),
        "impossibleWithoutOutputZero": (~reachable & ~tied).sum(0).tolist(),
        "impossibleWithoutAnyZero": (
            (~reachable) & ~tied & ~(scores[:, 0] == 0).any(-1)[:, None]
        )
        .sum(0)
        .tolist(),
        "changed": int(changed.sum()),
        "bothChanged": int(changed.all(1).sum()),
        "commonShift": common,
        "contrastShift": contrast,
        "nonzero": (parts != 0).sum(0).tolist(),
        "meanAbsolute": np.mean(abs(parts), axis=0).tolist(),
        "peakAbsolute": np.max(abs(parts), axis=0).tolist(),
    }


def audit(folder, seal):
    from rtm_repair_memodaydory_opposite_check import verify
    from rtm_repair_memodaydory_opposite_grid_check import verify as grid_check

    path = folder / "opposite.json"
    raw = io.load(path, seal)
    if (
        json.loads(path.read_text())
        != {**META, "raw": io.sha(path.with_suffix(".npz"))}
        or set(raw) != {"grid", "scores", "parts", "votes", "reachable"}
        or not grid_check(raw["grid"], raw["scores"])
    ):
        raise ValueError("Wrong grid or capture")
    for key, shape, dtype in (
        ("parts", (3, 784, 4), np.float64),
        ("votes", (3, 784, 16, 2), np.bool_),
        ("reachable", (3, 784, 2), np.bool_),
    ):
        if raw[key].shape != shape or raw[key].dtype != dtype:
            raise ValueError("Invalid grid output")
    result = {}
    for j, name in enumerate(GRID):
        scores, parts, votes, reachable = [
            raw[k][j] for k in ("scores", "parts", "votes", "reachable")
        ]
        for x, y in zip((parts, votes, reachable), decompose(scores), strict=True):
            np.testing.assert_array_equal(x, y, strict=True)
        # A score is never relabeled as evidence. Exhaust all four test targets.
        total = np.zeros((4, 2), np.int64)
        for target in itertools.product((False, True), repeat=2):
            yes = np.tile(np.array(target, dtype=bool), (len(scores), 1))
            units = credit(scores, yes)
            if not verify(scores, parts, votes, reachable, yes, units):
                raise ArithmeticError("Exact verification failed")
            total += units.sum(0)
        if total.any():
            raise ArithmeticError("Complement symmetry failed")
        result[name] = summary(scores, parts, votes, reachable)
    linear, normalized = raw["scores"][:2]
    np.testing.assert_array_equal(linear > 0, normalized > 0)
    return {
        "registration": REG,
        "seal": seal,
        "verified": True,
        "components": list(PARTS),
        "allTargets": 4,
        "readouts": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_subparsers(dest="mode", required=True)
    for key in ("capture", "audit"):
        sub = modes.add_parser(key)
        sub.add_argument("folder", type=Path)
        if key == "audit":
            sub.add_argument("seal")
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        print(
            json.dumps(audit(args.folder, args.seal), sort_keys=True, allow_nan=False)
        )
