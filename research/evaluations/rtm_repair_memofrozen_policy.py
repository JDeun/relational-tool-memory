"""R7524. Freeze name-based abstention and all answer paths without scoring."""

import numpy as np
import rtm_repair_memofrozen_data as src
from rtm_repair_memoabstain_policy import sigmoid
from rtm_repair_memobranch_policy import EPS, choose, direct, gap, parse, read
from rtm_repair_memobranch_policy import METHODS as OLD

io, REG, PINS = src.io, src.REG, src.PINS
DEST = src.file(7524, "policy")
# Keep positions compatible with R7506. Two duplicate diagnostic columns
# preserve that layout but do not use the previous routing policies.
METHODS = (*OLD[:7], "cosine duplicate", "internal duplicate", *OLD[9:])


def receipt(runs):
    sign = np.empty((32, 2), np.int8)
    for i in range(32):
        options = list(runs[i, 2, 1:])
        if len(options) != 2 or len(set(options)) != 2:
            raise ValueError("Ambiguous receipt")
        for j, printed in enumerate(options):
            sign[i, j] = 1 - 2 * options.index(printed)
    return sign


def routing(t, heads, slope):
    if (
        t.shape != (2, 32, 2, 2)
        or heads.shape != (32, 2, 2)
        or slope.shape != (2, 2)
        or not np.isin(heads, (-1, 1)).all()
        or not np.isfinite(t).all()
        or not np.isfinite(slope).all()
        or (slope < 0).any()
        or (slope > 16).any()
    ):
        raise ValueError("Changed reliability inputs")
    prob = sigmoid(
        slope[:, None, :, None, None] * t[:, :, :, None, :] * heads[None, ..., None]
    )
    follow = (t[:, :, :, None, :] < -EPS) == (heads[None, ..., None] < 0)
    use = prob * 0.75 > 0.5
    if (use & ~follow).any():
        raise ValueError("Unrequested source")
    return prob, follow, use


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
    old, aug = map(direct, [d["oldPhi"], d["testPhi"]])
    ties = (d["testPhi"][:, 2, 0] == d["testPhi"][:, 2, 1]).all(-1)
    margin, stats, channels = [
        np.stack(v) for v in zip(*(read(r, old, aug, ties) for r in raw), strict=True)
    ]
    if stats[:, -1].any():
        raise ValueError("Changed bypass logits")
    paths = choose(margin)
    copy = receipt(d["runs"])
    votes = np.where(
        use[..., None, None, None],
        paths,
        copy[None, :, None, None, None, :, None, None],
    )
    return {
        "paths": paths,
        "votes": votes,
        "use": use,
        "prob": prob,
        "follow": follow,
        "parsed": heads,
        "copy": copy,
        "name": t,
        "margin": margin,
        "stats": stats,
        "channels": channels,
        "methods": np.array(METHODS),
        "ties": ties,
    }


def report():
    d = io.load(src.DEST, PINS[7521])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7522)]
    return {
        "run": 7524,
        "registration": REG,
        "sources": [PINS[n] for n in (7521, 7522, 7523)],
        "layout": "R7506 reader paths under one frozen source gate with literal copy on abstention. No color or function probe. Slopes fixed in R7521.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
