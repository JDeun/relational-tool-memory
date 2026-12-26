"""R7328. Check peer reliability transfer separately from the proposed write."""

import numpy as np
import rtm_repair_originprobe_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "c70d5803dbda3368fe5512a1e7091079e96fa51891f8fa09da17dcdb734aee14"
COMMIT = "ba8d2109eea545db799859ab4b81ffca94e1b7fd"
DEST = src.file(7328, "score")
EPS = 1e-12


def summarize(groups, passed):
    # [model, environment, operation, policy, method]
    diff = groups[:, :, :, 0, 2] - groups[:, :, :, 1, 2]
    avg = diff.mean(1)
    trust = (
        (avg.mean(1) >= 0.01 - EPS)
        & (((avg.sum(1, keepdims=True) - avg) / 7).min(1) > EPS)
        & (diff.mean(2).min(1) >= -0.01 - EPS)
        & passed
    )
    peer = groups[:, :, :, 0].mean(1)
    full = peer.mean(1, keepdims=True)
    rows = np.concatenate([full, (8 * full - peer) / 7], 1)
    scores = np.concatenate(
        [
            rows[..., [0, 1, 2, 4, 5]],
            *[rows[..., i : i + 81].max(-1, keepdims=True) for i in (6, 87, 168)],
            rows[..., 249:],
        ],
        -1,
    )
    gaps = rows[..., 3, None] - scores
    ok = (
        (gaps[:, 0] >= np.array([0.03] + [0.01] * 8) - EPS)
        & (gaps[:, 1:].min(1) > EPS)
        & passed[:, None]
    )
    return {"trustDelta": diff, "trust": trust, "gaps": gaps, "internal": ok}


def integrate(index, f):
    prior = np.repeat(((1 - p.peer.LEVELS) / 3)[:, None], 4, 1)
    prior[:, 0] = p.peer.LEVELS
    w = np.einsum("ek,ew,v,b->ekwvb", f["law"], prior, [0.5, 0.5], [0.8, 0.2])
    state = f["state"]
    mix = np.stack(
        [np.einsum("ekwvb,kwvbsa->esa", w, state == j) for j in range(4)], -1
    )
    edited = (
        np.einsum(
            "ekwvb,kwvbsa->ea",
            w,
            (state != np.arange(4)[None, :, None, None, None, None]).astype(float),
        )
        / 16
    )
    slot = index[:, 0] * 2 + index[:, 1]
    sign = 0.5 - index[:, 2]
    groups = []
    for raw in f["raw"]:
        ticket = 0.5 + np.einsum(
            "etar,rtm,t->etam", mix[:, slot], raw, sign, optimize=True
        )
        groups.append(
            np.stack([ticket[:, index[:, 0] == j].mean(1) for j in range(8)], 1)
        )
    g = np.stack(groups)
    clean = (0.5 + f["raw"][:, 0] * sign[None, :, None]).sum(1)
    return {
        "groups": g,
        "clean": mix[..., 0].mean(1),
        "edit": edited,
        "correct": clean,
        **summarize(g, f["passed"]),
    }


def inputs():
    if LOCK != PINS[7327]:
        raise ValueError("Changed choices")
    return io.load(src.DEST, PINS[7324])["index"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7328,
        "registration": p.REG,
        "sources": [PINS[7324], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by model, environment, operation, inspection, method. Trust uses existing fusion. Gaps by model, full or one operation omitted, off, relation, fusion, common, add, three grids and pure. Correct uses fully intact records.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
