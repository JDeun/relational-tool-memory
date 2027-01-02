"""R7331. Equal panel weighting under independent unknown archive and inspection quality."""

import numpy as np
import rtm_repair_monitorfit_policy as p

io, PINS = p.io, p.PINS
LOCK = "9d78ff9f5afa17f921c6dbb6f0320d7a5664ad2e6bf4708b2b8884a38cd4cde3"
COMMIT = "ba8d2109eea545db799859ab4b81ffca94e1b7fd"
DEST = p.file(7331, "score")
SOURCES = (*p.peer.base.IDS, 7318, 7324, 7327, 7330)
EPS = 1e-12


def votes(index, raw, state, w):
    # Integrate over branches first. Keep the four resulting orientations
    # distinct until applying the actual observed model votes at each slot.
    groups = []
    clean = []
    edit = []
    for idx, votes, codes in zip(index, raw, state, strict=True):
        labels = codes.reshape(-1, 16, state.shape[-1])
        mass = np.stack(
            [
                np.einsum(
                    "en,nsa->esa", w.reshape(len(w), -1), labels == i, optimize=True
                )
                for i in range(4)
            ],
            -1,
        )
        start = np.arange(4)[:, None, None, None, None]
        edits = (codes != start).astype(float).reshape(len(labels), 16, -1)
        edit.append(np.einsum("en,na->ea", w.reshape(len(w), -1), edits.mean(1)))
        clean.append(mass[..., 0].mean(1))
        slot = idx[:, :2] @ np.array([2, 1])
        z = np.einsum(
            "etar,mrtg,t->eamg", mass[:, slot], votes, 0.5 - idx[:, 2], optimize=True
        )
        groups.append(0.5 + z / 128)
    return {
        "accuracy": np.stack(groups, 1),
        "clean": np.stack(clean, 1),
        "edit": np.stack(edit, 1),
    }


def weights(env):
    p0, e = env.T
    prior = np.repeat(((1 - p0) / 3)[:, None], 4, 1)
    prior[:, 0] = p0
    return np.einsum(
        "eck,ew,v,eb->eckwvb", p.counts(env), prior, [0.5, 0.5], np.stack([1 - e, e], 1)
    )


def direct(a):
    peer = a[:, :, 0]
    grid = peer[..., 4:]
    fit = (grid.sum(1, keepdims=True) - grid) / 7
    chosen = (fit >= fit.max(-1, keepdims=True) - EPS).argmax(-1)
    comparison = np.concatenate(
        [peer[..., [0, 1, 33, 3]], np.take_along_axis(grid, chosen[..., None], -1)],
        axis=-1,
    )
    gap = peer[..., 2, None] - comparison
    avg = gap[:12].mean(0)
    ok = (avg.mean(0) >= np.array([0.03, 0.01, 0.01, 0.01, 0.01]) - EPS) & (
        ((avg.sum(0) - avg) / 7).min(0) > EPS
    )
    return {"chosen": chosen, "gap": gap, "internal": ok}


def gain(delta):
    main = delta[:12]
    avg = main.mean(0)
    return (
        (avg.mean(0) >= 0.005 - EPS)
        & (((avg.sum(0) - avg) / 7).min(0) > EPS)
        & (main.mean(1).min(0) >= -0.01 - EPS)
    )


def summarize(a, mean):
    reference = np.stack([a[:, :, i, :, 2] for i in (1, 3)], -1)
    delta = a[:, :, 0, :, 2, None] - reference
    error = mean[None, :, :, [0, 1, 2, 3, 4, 7], :] - p.ENV[:, None, None, None, :]
    mse = np.einsum("eck,eckar->ear", p.counts(p.ENV), error**2)
    return {"delta": delta, "trust": gain(delta), "mse": mse, **direct(a)}


def panels():
    idx = np.stack(
        [
            x["index"]
            for x in [*p.peer.base.load_data(), io.load(p.fresh.src.DEST, PINS[7324])]
        ]
    )
    first = io.load(p.peer.base.DEST, PINS[7318])["raw"]
    new = io.load(p.fresh.DEST, PINS[7327])["raw"]
    raw = np.concatenate([first, new[..., [0, 1, 2, 249, *range(6, 87)]][None]], axis=0)
    if raw.shape != (8, 2, 4, 128, 85):
        raise ValueError("Unaligned method banks")
    return idx, raw


def report():
    if LOCK != PINS[7330]:
        raise ValueError("Changed archive decisions")
    f = io.load(p.DEST, LOCK)
    index, raw = panels()
    out = votes(index, raw, f["state"], weights(p.ENV))
    return {
        "run": 7331,
        "registration": p.REG,
        "sources": [PINS[n] for n in SOURCES],
        "freeze": LOCK,
        "commit": COMMIT,
        "environments": p.ENV.tolist(),
        "layout": "Environment, panel, policy, model, method. MSE for joint, no control, control only, peer, fixed, plug-in. Trust compares joint with no control and peer. Last two environments excluded from acceptance. Direct uses identical receipts.",
    }, {**out, **summarize(out["accuracy"], f["mean"])}


if __name__ == "__main__":
    io.save(DEST, *report())
