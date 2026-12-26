"""PENUMBRA. Integrate frozen learners over latent switches and audit paths."""

import json
import sys
from fractions import Fraction as Q
from math import fsum
from pathlib import Path

import rtm_repair_memodaydory_apogee as a
import rtm_repair_memodaydory_umbra as u
import torch
from rtm_repair_memodaydory_apogee import n, z

METRICS = ("accuracy", "brier", "H", "checks", "audit", "net")


def laws():
    result = {h: [] for h in z.RATES}
    for step, states, _, _ in n.prefixes(z.RATES, 8):
        if step == 8:
            for h, pair in states.items():
                result[h].append(pair)
    for law in result.values():
        if len(law) != 256 or sum(map(sum, law)) != 2 * n.SCALE**8:
            raise ArithmeticError("support")
    return result


def aggregate(items):
    return [tuple(map(sum, zip(*row, strict=True))) for row in zip(*items, strict=True)]


def decode(p):
    return [Q(float(x)) for x in p]


def choices(cuts, values):
    return [(q >= n.HALF, a.policy_id(cuts, q)) for q in values]


def report(book, beliefs, law):
    denom = sum(map(sum, law))
    rows = []
    for b, (up, down) in zip(beliefs, law, strict=True):
        h, c, r, v = book.evaluate(b, Q(up, up + down))
        acc = up if b >= n.HALF else down
        err = up * (1 - b) ** 2 + down * b**2
        rows.append(
            [
                acc / denom,
                float(err / denom),
                *[float(k * (up + down) / denom) for k in (h, c, r, v)],
            ]
        )
    return dict(zip(METRICS, map(fsum, zip(*rows, strict=True)), strict=True))


def changes(x, y):
    return int((x - y).abs().reshape(len(x), -1).amax(1).gt(1e-9).sum())


def check_edits(ctx, x, theta, cuts):
    def snapshot(source):
        return u.infer(ctx, source, theta, "matrix", True)

    before = snapshot(x)
    labels = choices(cuts, decode(before[-1]))
    names = ("update", "state", "features", "probability")
    rows = []
    for j in range(8):
        edited = x.clone()
        edited[:, j] = 1 - edited[:, j]
        now = snapshot(edited)
        rows.append(
            {k: changes(b, c) for k, b, c in zip(names, before, now, strict=True)}
        )
        new = choices(cuts, decode(now[-1]))
        for col, k in enumerate(("cause", "policy")):
            rows[-1][k] = sum(
                old[col] != cur[col] for old, cur in zip(labels, new, strict=True)
            )
        untouched = edited.clone()
        untouched[::2] = x[::2]
        mixed = snapshot(untouched)
        for old, current, other in zip(before, now, mixed, strict=True):
            if not torch.equal(old[::2], other[::2]) or not torch.equal(
                current[1::2], other[1::2]
            ):
                raise ArithmeticError("interference")
        for saved in (before, now):
            edited[:, j] = 1 - edited[:, j]
            if not all(
                torch.equal(prev, cur)
                for prev, cur in zip(saved, snapshot(edited), strict=True)
            ):
                raise ArithmeticError("restore")
    return {
        "flips": 8 * len(x),
        "per_position": rows,
        "sums": {k: sum(row[k] for row in rows) for k in rows[0]},
        "undo_reapply": True,
        "alternate_rows_unchanged": True,
    }


def compare(left, right, cuts):
    error = float((left - right).abs().max())
    count = sum(
        x != y
        for x, y in zip(
            choices(cuts, decode(left)), choices(cuts, decode(right)), strict=True
        )
    )
    return {
        "max_error": error,
        "decision_changes": count,
        "tie": error <= 1e-9 and count == 0,
    }


def evaluate(model, book, cuts, worlds):
    seed = model["seed"]
    w = {k: torch.tensor(v, dtype=u.DT) for k, v in model["weights"].items()}
    x = u.bits()
    ctx = u.context(seed, x)
    primary = w["matrix"]
    pred = {k: u.infer(ctx, x, w.get(k, primary), k) for k in (*u.MODELS, *u.MODES)}
    comparisons = {
        k: compare(pred["matrix"], pred[k], cuts) for k in ("exact", "literal")
    }
    beliefs = {k: decode(v) for k, v in pred.items()}
    beliefs["ignore"] = [n.HALF] * 256
    beliefs["latest"] = [Q(49, 86) if i % 2 else Q(1, 14) for i in range(256)]
    beliefs["mixture"] = list(map(n.posterior, aggregate(worlds.values())))
    rows = []
    for h, law in worlds.items():
        for method, values in {**beliefs, "known": list(map(n.posterior, law))}.items():
            rows.append({"h": str(h), "method": method, **report(book, values, law)})
    return {
        "seed": seed,
        "comparisons": comparisons,
        "edits": check_edits(ctx, x, primary, cuts),
        "rows": rows,
    }


@torch.no_grad()
def study(path):
    models = json.loads(Path(path).read_text())
    if tuple(m["seed"] for m in models) != u.SEEDS:
        raise ValueError("unexpected model")
    book = z.compile_book()
    cuts, _ = a.compile_cuts()
    worlds = laws()
    return {
        "common_calibration": 8 / 128,
        "results": [evaluate(m, book, cuts, worlds) for m in models],
    }


if __name__ == "__main__":
    u.setup()
    print(json.dumps(study(sys.argv[1]), sort_keys=True, allow_nan=False))
