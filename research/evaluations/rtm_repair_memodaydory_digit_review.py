"""Descriptive post-seal checks on the registered digit panel only."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

DIGEST = "dcef78c765cc94213a345ed5860fcc460803e3ef5426120c62bf958235ac57e7"
CANDIDATE = 27
DIRECT = (1, 2, 3, 4, 5, 11, 12, 13, 14, 15, 16, 17, 22, 23, 24, 25, 26, 29, 30, 31)


def restore(h, delta):
    """Simulate FP32 add/subtract. Only the original bad words are retained."""
    if (
        h.dtype != np.float32
        or delta.dtype != np.float32
        or h.ndim != 3
        or h.shape != delta.shape
        or h.shape[1] % 2
        or not np.isfinite(h).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected finite even endpoint batches")
    end = h + delta
    undo = end - delta
    lost = undo.view(np.uint32) != h.view(np.uint32)
    saved = h[lost].copy()
    err = float(np.max(np.abs(undo.astype(float) - h)))
    undo[lost] = saved
    if undo.tobytes() != h.tobytes() or (undo + delta).tobytes() != end.tobytes():
        raise ValueError("Repair or reapplication failed")
    return {
        "components": int(lost.sum()),
        "rows": int(lost.any(-1).sum()),
        "pairs": int(lost.reshape(len(h), h.shape[1] // 2, -1).any(-1).sum()),
        "maxError": err,
        "savedBytes": np.packbits(lost).nbytes + saved.nbytes,
        "restored": True,
        "reapplied": True,
    }


def report(folder):
    path = folder / "digit.json"
    raw = io.load(path, DIGEST)
    meta = json.loads(path.read_text())
    saved, checked, detail, fuse = (
        json.loads((folder / f"{tag}.json").read_text())
        for tag in ("scores", "check", "detail", "fuse")
    )
    if (
        not all(b["seal"] == DIGEST for b in (checked, detail, fuse))
        or not checked["reproduced"]
        or not fuse["verified"]
        or not detail["crossing"]["restored"]
        or not detail["replay"]["restored"]
    ):
        raise ValueError("Require completed sealed analysis")
    from rtm_repair_memodaydory_digit_prepare import TEST, design, targets

    layout = design(TEST)[1]
    yes = targets(TEST)[0]
    s = raw["scores"]
    good = (s > 0) == yes
    hits = good.sum((1, 2, 3))
    total = raw["ns"].sum(1)
    best = min(DIRECT, key=lambda i: (-hits[i], total[i], i))
    b = CANDIDATE
    if (
        hits.tolist() != saved["hits"]
        or best != saved["bestDirect"]
        or good.all(-1).sum((1, 2)).tolist()
        != np.array(detail["paired"]["both"]).sum(-1).tolist()
    ):
        raise ValueError("Inconsistent grading")
    fixed = good[b] & ~good
    lost = good & ~good[b]

    def scenarios(a):
        return np.stack([a[:, layout // 4 == j].sum((1, 2)) for j in range(8)], axis=1)

    gain = scenarios(fixed) - scenarios(lost)
    if gain.tolist() != detail["relative"]["netPerSituation"]:
        raise ValueError("Mismatch by situation")
    deleted = hits[b] - hits[:, None] - gain
    without = []
    for j in range(8):
        mask = layout // 4 != j
        local = good[:, mask].sum((1, 2))
        if not np.array_equal(local[b] - local, deleted[:, j]):
            raise ValueError("Exclusion failed")
        top = max(local[list(DIRECT)])
        without.append(int(local[b] - top))
    hist = {}
    for j, arm in enumerate(meta["trace"]):
        h = raw["h42"][j]
        vec = raw["vectors"][j]
        early = raw["early"][j]

        def maximum(t):
            return float(np.linalg.norm(t.astype(float), axis=-1).max())

        hist[str(arm)] = {
            "earlyRows": int(early.any(-1).sum()),
            "maxEarly": maximum(early),
            "maxH42": maximum(h),
            "maxVector": maximum(vec),
            "contracted": int((raw["diag"][j, :, ::2, 1] < 0).sum()),
            **restore(h, vec),
        }
    cells = {}
    numeric = raw["numeric"]
    for name, mask in (
        ("shared", raw["shared"]),
        ("near", raw["near"]),
        ("boundary", raw["boundary"]),
        ("otherNumeric", numeric & ~(raw["shared"] | raw["near"] | raw["boundary"])),
        ("other", ~numeric),
    ):
        part = good[:, mask]
        if part.sum((1, 2)).tolist() != checked["quantities"][name]["hits"]:
            raise ValueError("Subset mismatch")
        cells[name] = {
            "both": part.all(-1).sum(1).tolist(),
            "groups": sorted(set((layout[mask] // 4).tolist())),
            "meanGap": np.abs(np.diff(s[:, mask].astype(float), axis=-1))
            .mean((1, 2))
            .tolist(),
        }
    changes = []
    for i in range(len(hits)):
        pairs = []
        for x, y, j in np.argwhere(good[i] != good[b]):
            pairs.append(
                [
                    int(layout[x, y] // 4),
                    int(x),
                    int(y),
                    int(j),
                    bool(good[b, x, y, j]),
                    float(s[i, x, y, j]),
                    float(s[b, x, y, j]),
                ]
            )
        changes.append(pairs)
    return {
        "seal": DIGEST,
        "cells": cells,
        "fixed": scenarios(fixed).tolist(),
        "lost": scenarios(lost).tolist(),
        "withoutOne": deleted.tolist(),
        "vsReselected": without,
        "changes": changes,
        "state": hist,
        "tokens": [
            [int(t.sum()), int(t.max(1).sum() * 8)]
            for t in (*raw["lengths"], *raw["isolatedLengths"], raw["briefLengths"])
        ],
        "identicalBits": np.flatnonzero((good == good[b]).all(axis=(1, 2, 3))).tolist(),
        "fasterBatches": (raw["ns"][b] < raw["ns"]).sum(axis=1).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
