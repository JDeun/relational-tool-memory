"""R7569. Freeze the learned memory mixture, control and repair predictions on each display."""

import numpy as np
import rtm_repair_memoselect_data as src
from rtm_repair_memofeedback_policy import cosine
from rtm_repair_memofrozen_policy import choose, gap, parse, receipt, routing

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7569, "policy")
METHODS = (
    "feedback",
    "vector",
    "external",
    "direct",
    "original joint",
    "train mean",
    "uniform",
    "cosine",
    "off",
    "full",
)
STATES = (
    "clean",
    "wrong past",
    "check only",
    "restored",
    "wrong check",
    "both wrong",
    "past only",
)


def readings(r, baseline, d):
    x = r["logits"]
    s = r["weights"]
    if (
        x.shape != (7, 7, 2, 1024, 2)
        or s.shape != (7, 4, 2, 1024, 3)
        or r["off"].shape != (1024, 2)
        or r["parameters"].shape != (4,)
        or len(set(r["parameters"])) != 1
        or r["channels"].shape != (2, 7, 1024, 3, 4)
        or r["ordinaryError"].shape != (24,)
        or r["identical"].shape != (2, 4)
        or np.min(s) < 0
        or np.max(s) > 1.00001
        or not all(np.isfinite(t).all() for t in r.values())
    ):
        raise ValueError("Unexpected trace layout")
    idx, world = d["liveRows"], d["liveWorld"]
    if (
        r["trainMean"].shape != (4, 3)
        or r["audited"].shape != (2, 7, 4, 2, 1024, 2)
        or r["auditWeights"].shape != (2, 7, 4, 2, 1024, 3)
        or not (r["parameters"] == 320).all()
        or r["liveLogits"].shape != (2, 64, 2)
        or r["liveNorm"].shape != (2, 64)
        or r["liveNorm"][0].any()
        or not r["liveNorm"][1].any()
        or idx.shape != (64,)
        or world.shape != (64,)
    ):
        raise ValueError("Missing training data or live checks")
    for a in (s, r["auditWeights"], r["trainMean"]):
        if a.min() < 0 or abs(a.sum(-1) - 1).max() > 1e-5:
            raise ValueError("Invalid source mixture")
    live = abs(r["liveLogits"] - np.stack([r["off"][idx], x[0, 0, world, idx]]))
    np.testing.assert_array_equal(live, r["liveError"])
    stats = np.array(
        [
            r["trainError"].max(),
            r["replayError"].max(),
            abs(r["off"] - r["native"]).max(),
            abs(x[0] - x[3]).max(),
            r["ordinaryError"].max(),
            abs(r["identical"]).max(),
            *live.max((1, 2)),
        ]
    )
    if (
        stats > [0.003, 0.003, 0.003, 1e-5, 0.0, 0.0, 0.003, 0.003]
    ).any() or not np.array_equal(r["ordinaryFirst"], r["ordinaryLast"]):
        raise ValueError("Changed neutral or recovered prediction")
    a = gap(x.reshape(7, 7, 2, 32, 2, 2, 2, 2, 2, 2)).transpose(3, 4, 5, 6, 7, 2, 0, 1)
    off = gap(r["off"].reshape(32, 2, 2, 2, 2, 2, 2))[..., None, None]
    raw = a[..., :1]
    shifted = a - off[..., None]
    shifted[..., 3] = a[..., 3]
    cos = np.broadcast_to(baseline[:, None, None, None, None], a.shape[:-1])
    out = np.concatenate(
        [shifted, cos[..., None], np.broadcast_to(off, a.shape[:-1])[..., None], raw],
        -1,
    )
    signed = choose(out)
    for i, j in ((0, 3), (0, 5), (1, 4)):
        alt = signed[..., j, :] if j == 3 else signed[..., ::-1, j, :]
        if not np.array_equal(signed[..., i, :], alt):
            raise ValueError("Same observed history yielded different choices")
    if not np.array_equal(s[0], s[3]):
        raise ValueError("Restored weights changed")
    return out, stats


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
    t = np.stack([gap(r["name"]) for r in raw])
    prob, follow, use = routing(t, heads, d["slope"])
    baseline = cosine(d["testPhi"])
    margin, stats = [
        np.stack(v) for v in zip(*(readings(r, baseline, d) for r in raw), strict=True)
    ]
    paths = choose(margin)
    copy = receipt(d["runs"])
    votes = np.where(
        use[..., None, None, None, None],
        paths,
        copy[None, :, None, None, None, :, None, None, None],
    )
    return {
        "weights": np.stack([r["weights"][0, 0] for r in raw]),
        "paths": paths,
        "votes": votes,
        "use": use,
        "prob": prob,
        "follow": follow,
        "parsed": heads,
        "name": t,
        "copy": copy,
        "margin": margin,
        "stats": stats,
        "methods": np.array(METHODS),
        "states": np.array(STATES),
    }


def report():
    d = io.load(src.DEST, PINS[7566])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7567)]
    return {
        "run": 7569,
        "registration": REG,
        "sources": [PINS[n] for n in (7566, 7567, 7568)],
        "layout": "Model, item, language, function alias, request, printed value, hidden operation, seven record conditions, ten methods. Every method receives the same frozen source decision.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
