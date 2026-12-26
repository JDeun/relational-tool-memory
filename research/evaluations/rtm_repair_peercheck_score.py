"""R7322. Test whether a shared archive reliability estimate improves the answer."""

import numpy as np
import rtm_repair_peercheck_policy as p

io, PINS = p.io, p.PINS
LOCK = "d7b482b299cfa88fc7a61482a95d20ac521cfae17644ca46763fa4cffa8624c2"
COMMIT = "59a2114970c7ee078737cbf82d9207799403ceaa"
DEST = p.file(7322, "score")
SOURCES = (*p.base.IDS, 7318, 7321)


def evaluate(index, raw, state, law):
    base = np.repeat(((1 - p.LEVELS) / 3)[:, None], 4, axis=1)
    base[:, 0] = p.LEVELS
    w = np.einsum("ek,ew,v,b->ekwvb", law, base, [0.5, 0.5], [0.8, 0.2])
    prob = np.stack(
        [
            np.einsum("ekwvb,pkwvbta->epta", w, state == i, optimize=True)
            for i in range(4)
        ],
        axis=-1,
    )
    edit = (
        np.einsum(
            "ekwvb,pkwvbta->epa",
            w,
            (state != np.arange(4)[None, None, :, None, None, None, None]).astype(
                float
            ),
            optimize=True,
        )
        / 16
    )
    results = []
    for j, idx in enumerate(index):
        votes = prob[:, j][:, idx[:, 0] * 2 + idx[:, 1]]
        results.append(
            0.5
            + np.einsum(
                "etar,mrtg,t->eamg", votes, raw[j], 0.5 - idx[:, 2], optimize=True
            )
            / 128
        )
    return {
        "accuracy": np.stack(results, 1),
        "clean": prob[..., 0].mean(2),
        "edit": edit,
    }


def summarize(a):
    delta = a[:, :, 0, :, 2] - a[:, :, 1, :, 2]
    avg = delta.mean(0)
    trust = (
        (avg.mean(0) >= 0.01 - 1e-12)
        & (((avg.sum(0) - avg) / 6).min(0) > 1e-12)
        & (delta.mean(1).min(0) >= -0.01 - 1e-12)
    )
    grid = a[:, :, 0, :, 4:]
    fit = (grid.sum(1, keepdims=True) - grid) / 6
    j = (fit >= fit.max(-1, keepdims=True) - 1e-12).argmax(-1)
    peer = a[:, :, 0]
    comparison = np.concatenate(
        [peer[..., [0, 1, 33, 3]], np.take_along_axis(grid, j[..., None], -1)], axis=-1
    )
    gap = peer[..., 2, None] - comparison
    reduced = gap.mean(0)
    ok = (reduced.mean(0) >= np.array([0.03, 0.01, 0.01, 0.01, 0.01]) - 1e-12) & (
        ((reduced.sum(0) - reduced) / 6).min(0) > 1e-12
    )
    return {"gain": delta, "trust": trust, "chosen": j, "gap": gap, "internal": ok}


def inputs():
    if PINS[7321] != LOCK:
        raise ValueError("Choices changed")
    f = io.load(p.DEST, LOCK)
    return (
        np.stack([x["index"] for x in p.base.load_data()]),
        io.load(p.base.DEST, PINS[7318])["raw"],
        f,
    )


def report():
    idx, raw, f = inputs()
    x = evaluate(idx, raw, f["state"], f["law"])
    return {
        "run": 7322,
        "registration": p.REG,
        "sources": [PINS[n] for n in SOURCES],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Environment, panel, action, model, method. Trust by model compares peer vs frozen .70. Internal gaps vs off, relation, fixed, pure, cross-fitted.",
    }, {**x, **summarize(x["accuracy"])}


if __name__ == "__main__":
    io.save(DEST, *report())
