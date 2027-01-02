"""ALCOR. Population audit of frozen, editable reliability summaries."""

import json
import sys
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
from statistics import mean

import rtm_repair_memodaydory_penumbra as p
import rtm_repair_memodaydory_spica as s
from rtm_repair_memodaydory_penumbra import n, z

NEW = tuple(Q(i, 16) for i in (3, 5, 11, 13))
WIDTH = 8
METHODS = ("learned", "subset", "latest3", "latest")


def worlds():
    # n.prefixes returns oldest-first paths in ascending integer order.
    data = {h: [] for h in (*z.RATES, *NEW)}
    for step, states, _, _ in n.prefixes(tuple(data), WIDTH):
        if step == WIDTH:
            for h, cell in states.items():
                data[h].append(cell)
    for law in data.values():
        if len(law) != 1 << WIDTH or sum(map(sum, law)) != 2 * n.SCALE**WIDTH:
            raise ArithmeticError("invalid observation mass")
    return {
        "train": {h: data[h] for h in z.RATES},
        "heldout": {h: data[h] for h in NEW},
    }


def latest():
    return [Q(49, 86) if word & 1 else Q(1, 14) for word in range(1 << WIDTH)]


def shifts(beliefs, reference, law):
    total = weak = reverse = 0
    for q, r, (u, d) in zip(beliefs, reference, law, strict=True):
        total += u + d
        weak += (u + d) * (float(abs(r - n.HALF) - abs(q - n.HALF)) > 1e-9)
        reverse += (u + d) * ((q >= n.HALF) != (r >= n.HALF))
    return {"weaker": weak / total, "reverse": reverse / total}


def calibrated(codes, law):
    # Aggregate the joint masses before dividing. No true per-rate decoder.
    by_cell = defaultdict(lambda: [0, 0])
    for i, (u, d) in zip(codes, law, strict=True):
        by_cell[i][0] += u
        by_cell[i][1] += d
    q = {i: n.posterior(pair) for i, pair in by_cell.items()}
    return [q[i] for i in codes]


def score(book, values, reference, law):
    # Identical predictions share a decision, so sum their exact U,D masses.
    pooled = defaultdict(lambda: [0, 0])
    for q, (u, d) in zip(values, law, strict=True):
        pooled[q][0] += u
        pooled[q][1] += d
    return {
        **p.report(book, pooled.keys(), pooled.values()),
        **shifts(values, reference, law),
    }


def unpack(item, width):
    masks = tuple(item["masks"])
    vals = list(map(Q, item["beliefs"]))
    if len(masks) != width or any(
        type(m) is not int or not 0 < m < 1 << WIDTH for m in masks
    ):
        raise ValueError("mask")
    if len(vals) != 1 << width or any(not 0 <= v <= 1 for v in vals):
        raise ValueError("decoder")
    cells = s.codes(masks, WIDTH)
    if len(set(cells)) != len(vals):
        raise ValueError("redundant basis")
    return masks, cells, [vals[i] for i in cells]


def revisions(masks):
    # The online update needs just the cell and the precompiled position code.
    # s.check independently re-encodes each possible source as a reference.
    delta = [s.encode(1 << j, masks) for j in reversed(range(WIDTH))]
    trials = s.check(masks, WIDTH)
    return {
        "masks": masks,
        "flips": trials,
        "changed_cells": (1 << WIDTH) * sum(bool(d) for d in delta),
        "bits_changed_by_position": [d.bit_count() for d in delta],
        "original_reads": 0,
        "undo_reapply": True,
    }


def decompose(rows):
    by_method = {r["method"]: r for r in rows}
    out = {}
    for k in METHODS:
        trained = by_method[k]
        exact = by_method[k + "_true"]
        full = by_method["full"]
        out[k] = {
            "summary_loss": full["net"] - exact["net"],
            "estimation_loss": exact["net"] - trained["net"],
            "total_loss": full["net"] - trained["net"],
            "summary_brier": exact["brier"] - full["brier"],
            "estimation_brier": trained["brier"] - exact["brier"],
        }
    return out


def assess(book, laws, models):
    total = p.aggregate(laws.values())
    reference = latest()
    estimates = {"latest_known": reference, "full": list(map(n.posterior, total))}
    for method, (_, cells, beliefs) in models.items():
        estimates[method] = beliefs
        estimates[method + "_true"] = calibrated(cells, total)
    if estimates["latest_true"] != reference:
        raise ArithmeticError("latest calibration")
    rows = []
    for h, law in laws.items():
        rows.extend(
            {"method": k, "h": str(h), **score(book, v, reference, law)}
            for k, v in estimates.items()
        )
    means = [
        {"method": k, **score(book, v, reference, total)} for k, v in estimates.items()
    ]
    for row in means:
        for name in (*p.METRICS, "reverse", "weaker"):
            avg = mean(r[name] for r in rows if r["method"] == row["method"])
            if abs(row[name] - avg) > 1e-12:
                raise ArithmeticError("unequal rate weighting")
    losses = decompose(means)
    if any(x < -1e-12 for gap in losses.values() for x in gap.values()):
        raise ArithmeticError("mixture optimum violated")
    return {"rows": rows, "means": means, "losses": losses}


def evaluate(book, laws, model):
    models = {
        k: unpack(model["methods"][k], 1 if k == "latest" else 3) for k in METHODS
    }
    return {
        "seed": model["seed"],
        "n": model["n"],
        "edits": {k: revisions(v[0]) for k, v in models.items()},
        **{split: assess(book, group, models) for split, group in laws.items()},
    }


def study(path):
    frozen = json.loads(Path(path).read_text())
    if len(frozen) != 9 or len({(m["seed"], m["n"]) for m in frozen}) != 9:
        raise ValueError("unexpected frozen models")
    book = z.compile_book()
    laws = worlds()
    return {
        "study": "ALCOR",
        "results": [evaluate(book, laws, m) for m in frozen],
        "common_calibration": WIDTH / 128,
        "units": "Shared calibration cost excluded. *_true and full use the split-specific mixture. Summary loss is full-word net minus exact cell net. Estimation loss is exact cell net minus frozen cell net. Weaker means confidence fell by more than 1e-9 versus latest_known. A tie predicts U. Edit counts cover all words and positions.",
    }


if __name__ == "__main__":
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
