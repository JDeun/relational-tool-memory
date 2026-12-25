"""Content-blind ceilings for marker-only decisions in an abstract design."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "82dedbb0c6a5722437d93f4e09d3a04d6a6120ff"
REFERENCE = [0, 1, 2, 0, 0, 2, 1, 0]
META = {
    "registration": REG,
    "reference": REFERENCE,
    "marker": ["none", "first", "second"],
    "columns": ["answerSimple", "conflictSimple", "answerFull", "conflictFull"],
    "index": "4*c + 2*y + r",
    "order": "lexicographic",
    "perTable": [32, 16, 32, 16],
    "tableIdHidden": True,
}


def candidates():
    digit = 3 ** np.arange(7, -1, -1)
    p = (np.arange(3**8)[:, None] // digit) % 3
    return p[
        ((p[:, :4] > 0).sum(1) == 2)
        & ((p[:, 4:] > 0).sum(1) == 2)
        & ((p == 1).sum(1) == 2)
    ].astype(np.int64)


def limits(p, answer, full):
    """Encode observable classes, then add signed counts before taking norms."""
    if (
        not isinstance(p, np.ndarray)
        or p.shape[1:] != (8,)
        or not len(p)
        or p.dtype != np.int64
        or p.min() < 0
        or p.max() > 2
    ):
        raise ValueError("Expected eight ternary markers")
    i, q, s = np.indices((8, 2, 2 if answer else 1)).reshape(3, -1)
    c = i // 4
    marker = p[:, i]
    change = q == c
    label = np.where(change, (i % 2 == s), (i // 2 % 2 == 1)) if answer else change
    if full:
        # The marker pins both D bits to 1. Absent a marker, exactly D_c is 1.
        contrast = np.where(marker == 0, c, marker + 1)
        key = 4 * (q * 2 + s) + contrast
    else:
        key = 2 * (q * 2 + s) + ((marker != 0) | change)
    groups = key + 16 * np.arange(len(p))[:, None]
    balance = np.zeros(16 * len(p), dtype=np.int64)
    # Flatten both operands in the same order regardless of array strides.
    np.add.at(balance, groups.ravel(), np.tile(np.where(label, 1, -1), len(p)))
    a = balance.reshape(len(p), 16)
    single = (len(q) + np.abs(a).sum(1)) // 2
    pooled = len(q) + np.abs(a[:, None, :] + a[None, :, :]).sum(-1) // 2
    return single, pooled


def counts(p):
    tabs = [
        limits(p, answer, full) for full in (False, True) for answer in (True, False)
    ]
    return tuple(np.stack(v, axis=-1) for v in zip(*tabs, strict=True))


def capture(folder):
    p = candidates()
    one, two = counts(p)
    io.save(folder / "surface.json", META, {"schedules": p, "one": one, "two": two})


def joint_criterion(p):
    """Both markers must mix c, and both y and r balance within each (marker,c)."""
    ok = np.ones((len(p), len(p)), bool)
    i = np.arange(8)
    for marker in range(3):
        for c in range(2):
            member = (p == marker) & (i // 4 == c)
            for flag in (i % 2, (i // 2) % 2):
                imbalance = member @ (2 * flag - 1)
                ok &= imbalance[:, None] + imbalance[None, :] == 0
            n = member.sum(1)
            ok &= n[:, None] + n[None, :] == (4 if marker == 0 else 2)
    return ok


def summary(p, one, two):
    known = one[:, None, :] + one[None, :, :]
    rows = np.arange(len(p))
    if (
        (two > known).any()
        or not np.array_equal(two, two.transpose(1, 0, 2))
        or not np.array_equal(two[rows, rows], 2 * one)
        or (two[:, :, :2] > two[:, :, 2:]).any()
        or (one[:, :2] > one[:, 2:]).any()
    ):
        raise ArithmeticError("Invalid grouping or pooling")
    low = np.array([16, 12, 16, 12])
    if (two < 2 * low).any() or (one < low).any():
        raise ArithmeticError("Infeasible lower bound")
    balanced = (two == 2 * low).all(-1)
    np.testing.assert_array_equal(balanced, joint_criterion(p))
    index = {tuple(row): j for j, row in enumerate(p.tolist())}
    rev = np.where(p > 0, 3 - p, p)
    mirror = np.array([index[tuple(row)] for row in rev.tolist()])
    np.testing.assert_array_equal(mirror[mirror], rows)
    ref = index[tuple(REFERENCE)]
    opposite = mirror[ref]

    def distribution(a):
        vals, n = np.unique(a.reshape(-1, 4), axis=0, return_counts=True)
        return [
            {"hits": row, "count": int(mult)}
            for row, mult in zip(vals.tolist(), n, strict=True)
        ]

    def group(a, threshold):
        return {
            "size": int(a.size // 4),
            "jointFloor": int((a == threshold).all(-1).sum()),
            "minFullAnswerAtMinConflict": int(
                a[..., 2][a[..., 3] == threshold[3]].min()
            ),
            "minFullConflictAtMinAnswer": int(
                a[..., 3][a[..., 2] == threshold[2]].min()
            ),
            "frequencies": distribution(a),
        }

    return {
        "one": group(one, low),
        "two": group(two, 2 * low),
        "known": group(known, 2 * low),
        "mirror": group(two[rows, mirror], 2 * low),
        "hasPartner": int(balanced.any(1).sum()),
        "reference": {
            "single": one[ref].tolist(),
            "partnerships": int(balanced[ref].sum()),
            "flipped": rev[ref].tolist(),
            "hidden": two[ref, opposite].tolist(),
            "visible": known[ref, opposite].tolist(),
        },
    }


def audit(folder, seal):
    from rtm_repair_memodaydory_surface_check import verify

    file = folder / "surface.json"
    arrays = io.load(file, seal)
    if json.loads(file.read_text()) != {
        **META,
        "raw": io.sha(file.with_suffix(".npz")),
    } or set(arrays) != {"schedules", "one", "two"}:
        raise ValueError("Changed marker experiment")
    p, a, b = (arrays[k] for k in ("schedules", "one", "two"))
    if not verify(p, a, b):
        raise ArithmeticError("Independent audit failed")
    return {"registration": REG, "seal": seal, "verified": True, **summary(p, a, b)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_subparsers(dest="mode", required=True)
    for name in ("capture", "audit"):
        sub = modes.add_parser(name)
        sub.add_argument("folder", type=Path)
        if name == "audit":
            sub.add_argument("seal")
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        print(
            json.dumps(audit(args.folder, args.seal), allow_nan=False, sort_keys=True)
        )
