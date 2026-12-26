"""R7506. Commit the predictions, not their correctness, for each branch and gate."""

import re

import numpy as np
import rtm_repair_memobranch_data as src
from rtm_repair_memobind_policy import EPS, choose, gap
from rtm_repair_memopos_policy import direct

io, REG, PINS = src.io, src.REG, src.PINS
DEST = src.file(7506, "policy")
METHODS = (
    "internal",
    "off",
    "single",
    "external",
    "direct",
    "cosine",
    "legacy cosine",
    "cosine and copy",
    "old gate",
    "full",
    "bad past",
    "omit",
    "restored",
    "bad check",
    "both bad",
    "past only",
)


def parse(lines, names):
    # Read the two literal declarations. Nothing from the instruction, the event
    # table or the hidden role index enters this parser.
    roles = {}
    for row in lines:
        labels = re.findall('"([A-Za-z]{4})"', str(row))
        kinds = re.findall(r"function|printed slip|함수|전표", str(row))
        if len(labels) != 1 or len(kinds) != 1 or labels[0] in roles:
            raise ValueError("Malformed declaration")
        roles[labels[0]] = kinds[0] in ("function", "함수")
    if set(roles) != set(names) or sum(roles.values()) != 1:
        raise ValueError("Ambiguous declarations")
    return 1 if roles[names[0]] else -1


def routing(r, heads):
    f, n, c = (gap(r[k]) for k in ("function", "name", "color"))
    if f.shape != (32, 2, 2) or n.shape != f.shape or c.shape != (32, 2, 2, 2):
        raise ValueError("Invalid source questions")
    called = heads[..., None]
    asked = n[:, :, None, :] < -EPS
    older = (f[..., None] < -EPS) == asked
    first = c[..., 0]
    diff = first - c[..., 1]
    gates = np.stack(
        [
            choose(diff)[:, :, None, :] == called,
            older,
            asked == (called < 0),
            choose(first)[:, :, None, :] == called,
        ],
        -1,
    )
    return gates, np.stack([f, n, first, c[..., 1]], -1)


def read(r, old, aug, ties):
    x = r["logits"]
    if (
        x.shape != (13, 2, 1024, 2)
        or not np.array_equal(x[0, 0], x[0, 1])
        or r["parameters"].shape != (4,)
        or len(set(r["parameters"])) != 1
        or r["channels"].shape != (2, 1024, 4)
        or r["native"].shape != (1024, 2)
        or r["ordinaryError"].shape != (24,)
        or not all(np.isfinite(t).all() for t in r.values())
    ):
        raise ValueError("Unmatched paths")
    if not np.array_equal(r["ordinaryFirst"], r["ordinaryLast"]):
        raise ValueError("Changed ordinary choice")
    stats = np.array(
        [
            r["trainError"].max(),
            r["replayError"].max(),
            abs(x[0, 0] - r["native"]).max(),
            abs(x[1] - x[7]).max(),
            r["ordinaryError"].max(),
        ]
    )
    if (stats > [0.003, 0.003, 0.003, 1e-5, 0.003]).any():
        raise ValueError("Reproduction drift")
    mask = np.repeat(ties, 32)
    for j in range(1, 13):
        if not np.array_equal(
            x[j][:, mask], np.zeros_like(x[0][:, mask]) if j == 4 else x[0][:, mask]
        ):
            raise ValueError("Read changed on indistinguishable features")
    if r["channels"][:, mask].any():
        raise ValueError("Spurious contrast")
    a = gap(x.reshape(13, 2, 32, 2, 2, 2, 2, 2, 2)).transpose(0, 2, 3, 4, 5, 6, 1)
    off = a[0]
    cos, prev = [
        np.broadcast_to(t[:, None, None, None, None, :], off.shape) for t in (aug, old)
    ]
    val = np.stack(
        [
            a[1] - off,
            off,
            a[2] - off,
            a[3] - off,
            a[4],
            cos,
            prev,
            cos,
            a[1] - off,
            a[1],
            *(j - off for j in a[5:11]),
        ],
        -1,
    )
    if not np.array_equal(choose(val[..., 0]), choose(val[..., 12])):
        raise ValueError("Restoration changed a choice")
    return val, stats, choose(np.stack([a[11] - off, a[12] - off], -1))


def policy(d, raw):
    if (
        len(raw) != 2
        or not np.array_equal(d["display"], src.ROWS)
        or not np.array_equal(d["styles"], np.arange(32) % 16)
    ):
        raise ValueError("Changed panel")
    heads = np.empty((32, 2, 2), np.int8)
    for i, l, j in np.ndindex(32, 2, 2):
        heads[i, l, j] = parse(d["headers"][i, l, j], d["aliases"][i])
    gates, questions = [
        np.stack(v) for v in zip(*(routing(r, heads) for r in raw), strict=True)
    ]
    old, aug = map(direct, [d["oldPhi"], d["testPhi"]])
    ties = (d["testPhi"][:, 2, 0] == d["testPhi"][:, 2, 1]).all(-1)
    margin, stats, channels = [
        np.stack(v) for v in zip(*(read(r, old, aug, ties) for r in raw), strict=True)
    ]
    paths = choose(margin)
    use = gates[..., 0, None, None]
    off = paths[..., 1]
    votes = np.where(use[..., None], paths, off[..., None])
    votes[..., 7] = np.where(use, paths[..., 7], np.array([1, -1])[:, None])
    votes[..., 8] = np.where(gates[..., 1, None, None], paths[..., 8], off)
    return {
        "paths": paths,
        "votes": votes,
        "gates": gates,
        "questions": questions,
        "parsed": heads,
        "margin": margin,
        "stats": stats,
        "channels": channels,
        "methods": np.array(METHODS),
        "ties": ties,
    }


def report():
    d = io.load(src.DEST, PINS[7503])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7504)]
    return {
        "run": 7506,
        "registration": REG,
        "sources": [PINS[n] for n in (7503, 7504, 7505)],
        "layout": "Paths before gate and routed votes. Four gates: swapped colors and parsed header, two original forecasts, original instruction with parsed header, single color with parsed header. Channel removals are ungated.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
