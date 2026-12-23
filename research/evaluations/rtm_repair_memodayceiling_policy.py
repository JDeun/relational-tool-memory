"""R8560. Freeze vote and consistency routing without policy outcomes."""

import sqlite3

import numpy as np
import rtm_repair_memodayreuse_data as base
from rtm_repair_memodaycontext_sql import candidates, generate

io, PINS, MODELS = base.io, base.PINS, base.MODELS
REG = "40e664c5c8c31dd776889902493d1fb25c61da2e"
NAMES = ("policy", "score", "verify")
ARMS = ("internal", "majority", "fallback", "direct")
PANELS = ("previous", "fresh", "exhaustive")
SEED = 856001


def file(n, label):
    if n not in range(8560, 8563) or label != NAMES[n - 8560]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayceiling-{label}.json"


def read(n):
    if n not in range(8560, 8563):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8560]), PINS[n])


def freeze(tables, choices):
    if (
        tables.shape != (256, 8, 8)
        or tables.dtype.kind not in "iu"
        or tables.min() < 0
        or tables.max() > 7
    ):
        raise ValueError("Invalid table entries")
    if (
        choices.shape != (256,)
        or choices.dtype.kind not in "iu"
        or choices.min() < 0
        or choices.max() > 1
    ):
        raise ValueError("Invalid source selector")
    first, second = np.indices((8, 8))
    use = first != second
    a = (tables[:, use] == first[use]).sum(axis=1)
    b = (tables[:, use] == second[use]).sum(axis=1)
    fixed = np.maximum(a, b) == 56
    vote = (b > a).astype(np.int64)
    fallback = np.where(fixed, vote, choices)
    sources = np.stack([vote, fallback, choices]).astype(np.int64)
    return {
        "tables": tables,
        "fixed": fixed,
        "sources": sources,
        "counts": np.stack([a, b, 56 - a - b], axis=1),
    }


def apply(tables, sources, pairs):
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype.kind not in "iu"
        or (pairs < 0).any()
        or (pairs >= 8).any()
        or (pairs[:, 0] == pairs[:, 1]).any()
    ):
        raise ValueError("Expected two conflicting candidates")
    a, b = pairs.T
    return np.concatenate((tables[:, a, b][None], pairs.T[sources]), axis=0)


def report():
    frozen = []
    for n in (8555, 8556):
        raw = base.read(n)
        frozen.append(freeze(raw["tables"], raw["choices"]))
    out = {k: np.stack([r[k] for r in frozen]) for k in frozen[0]}
    out["previous"] = base.read(8554)["versions"][0]
    rows = generate(SEED, 32)
    out.update({"test_" + k: v for k, v in rows.items()})
    clean = candidates(rows, rows["observed"])
    wrong = candidates(rows, rows["changed"])
    out["fresh"] = clean
    out["wrong"] = wrong
    out["restored"] = candidates(rows, rows["observed"].copy())
    out["exhaustive"] = np.argwhere(~np.eye(8, dtype=bool))
    for key in (*PANELS, "wrong", "restored"):
        out[key + "Pred"] = np.stack(
            [apply(r["tables"], r["sources"], out[key]) for r in frozen]
        )
    return {
        "run": 8560,
        "registration": REG,
        "sources": [PINS[n] for n in (8554, 8555, 8556)],
        "models": MODELS,
        "arms": ARMS,
        "panels": PANELS,
        "seed": SEED,
        "selects": 64,
        "sqlite": sqlite3.sqlite_version,
        "layout": "Post hoc diagnostic of previously evaluated policies. No target used for routing. Fixed means unanimous source over all unequal day pairs. Sources for vote, fallback and direct. Predictions by model, arm, notice and order.",
    }, out


if __name__ == "__main__":
    io.save(file(8560, "policy"), *report())
