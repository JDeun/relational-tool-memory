"""R7539. Freeze the feedback, control and repair predictions on each display."""

import numpy as np
import rtm_repair_memofeedback_data as src
from rtm_repair_memofrozen_policy import choose, gap, parse, receipt, routing

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7539, "policy")
METHODS = (
    "feedback",
    "vector",
    "external",
    "direct",
    "disabled",
    "parallel",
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


def cosine(phi):
    if phi.ndim != 4 or phi.shape[:3] != (32, 3, 2) or not np.isfinite(phi).all():
        raise ValueError("Feature mismatch")
    delta = phi[:, 2, 0] - phi[:, 2, 1]
    a, b = (phi[:, :2] * delta[:, None, None, :]).sum(-1).transpose(1, 0, 2)
    same = (a + b) / 2
    return np.stack(
        (same, (a[:, ::-1] + b) / 2, b, same, (a + b[:, ::-1]) / 2, same[:, ::-1], a),
        -1,
    )


def readings(r, baseline):
    x = r["logits"]
    s = r["scale"]
    if (
        x.shape != (7, 6, 2, 1024, 2)
        or s.shape != (7, 4, 2, 1024, 2)
        or r["off"].shape != (1024, 2)
        or r["parameters"].shape != (4,)
        or len(set(r["parameters"])) != 1
        or r["channels"].shape != (2, 7, 1024, 4)
        or r["ordinaryError"].shape != (24,)
        or r["identical"].shape != (2, 4)
        or np.min(s) < 0
        or np.max(s) > 2
        or not all(np.isfinite(t).all() for t in r.values())
    ):
        raise ValueError("Unexpected trace layout")
    stats = np.array(
        [
            r["trainError"].max(),
            r["replayError"].max(),
            abs(r["off"] - r["native"]).max(),
            abs(x[0] - x[3]).max(),
            r["ordinaryError"].max(),
            abs(r["identical"]).max(),
        ]
    )
    if (stats > [0.003, 0.003, 0.003, 1e-5, 0.0, 0.0]).any() or not np.array_equal(
        r["ordinaryFirst"], r["ordinaryLast"]
    ):
        raise ValueError("Changed neutral or recovered prediction")
    a = gap(x.reshape(7, 6, 2, 32, 2, 2, 2, 2, 2, 2)).transpose(3, 4, 5, 6, 7, 2, 0, 1)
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
        np.stack(v) for v in zip(*(readings(r, baseline) for r in raw), strict=True)
    ]
    paths = choose(margin)
    copy = receipt(d["runs"])
    votes = np.where(
        use[..., None, None, None, None],
        paths,
        copy[None, :, None, None, None, :, None, None, None],
    )
    return {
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
    d = io.load(src.DEST, PINS[7536])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7537)]
    return {
        "run": 7539,
        "registration": REG,
        "sources": [PINS[n] for n in (7536, 7537, 7538)],
        "layout": "Model, item, language, function alias, request, printed value, hidden operation, seven record conditions, nine methods. Every method receives the same frozen source decision.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())
