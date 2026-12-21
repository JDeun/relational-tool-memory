"""R6994. Isolate the read that changes sign when only the request write changes."""

import numpy as np
import rtm_repair_glass_policy as prior

io, PINS = prior.io, prior.PINS
REG = "9785c29227523d3f6fd783f1005a493f87bfbc86"
MODES = ("split", "shared", "signal")
METHODS = (
    *prior.src.METHODS,
    *(
        kind + "_" + m
        for kind in ("odd", "heldRole", "exact", "oneOrder")
        for m in MODES
    ),
    "blankRoute",
    "blankRouteSoft",
    "bothStatus",
    "bothStatusSoft",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-glasspair-{label}.json"


DEST = file(6994, "policy")


def components(plane):
    if plane.shape != (3, 1024, 2) or not np.isfinite(plane).all():
        raise ValueError("Invalid channel panel")
    x = plane.astype(float)
    i = np.arange(1024)
    m = (x - x[:, i ^ 14]) / 2
    n = m[:, i ^ 2]
    return np.stack([m, (m - n) / 2, (m + n) / 2], axis=1)


def extra(raw, grid):
    i = np.arange(1024)
    idx = prior.read.base.unpack(i).astype(int)
    d, u, z = prior.read.layer.rows(64).T
    given = np.column_stack([u, u * z])
    plane = np.stack([raw[m + "Plane"] for m in MODES]).astype(float)
    parts = components(plane)
    odd = parts[:, 1]
    single = plane - plane[:, i ^ 2]
    paired = np.stack([prior.paired(raw, m) for m in MODES])
    avg = (paired + paired[:, i ^ 2]) / 2
    logits = np.stack([raw[m + "Logits"] for m in MODES]).astype(float)
    margin = logits[:, :, 0] - logits[:, :, 1]
    one = (margin + margin[:, i ^ 2]) / 2
    both = (prior.paired(raw, "blank") + prior.paired(raw, "route")) / 2
    status = prior.paired(raw, "status")
    double = (status + status[i ^ 4]) / 2
    table = []
    for h in grid:
        p = i ^ int(h < 0)
        contrast = np.stack(
            [
                *avg[:, p],
                *paired[:, p],
                *avg[:, p],
                *one[:, p],
                both,
                both,
                double,
                double,
            ]
        )
        role = prior.read.vote(contrast)
        strength = role.astype(float)
        strength[[13, 15]] = np.tanh(contrast[[13, 15]] / 4)
        centered = np.sign(odd[:, p]).astype(np.int8)
        first = np.sign(single[:, p]).astype(np.int8)
        if h < 0:
            centered[..., 1] *= -1
            first[..., 1] *= -1
        bits = np.stack([*centered, *centered, *([given] * 3), *first, *([given] * 4)])
        score = prior.old.judge(bits, strength, d, h)
        table.append((prior.read.vote(score[:, idx]), role[:, idx], bits[:, idx]))
    return *(np.stack(x, axis=1) for x in zip(*table, strict=True)), parts


def report():
    previous = io.load(prior.DEST, PINS[6991])
    grid = previous["grid"]
    rows = [
        extra(io.load(prior.src.file(n, name), PINS[n]), grid)
        for n, name in enumerate(prior.src.MODELS, 6989)
    ]
    choice, role, bits, parts = (np.stack(x) for x in zip(*rows, strict=True))
    fields = {"grid": grid, "parts": parts}
    for key, values in (("choice", choice), ("role", role), ("bits", bits)):
        fields[key] = np.concatenate([previous[key], values], axis=1)
    return {
        "run": 6994,
        "registration": REG,
        "sources": [PINS[n] for n in (6989, 6990, 6991)],
        "methods": METHODS,
        "layout": "R6991 with 16 extra readers. Parts by model, write mode, original M or its odd/even part, raw row before recoding, bit. Four passes for odd, heldRole, exact and combined controls. Two for oneOrder. Role stored as hard choice.",
    }, fields


if __name__ == "__main__":
    io.save(DEST, *report())
