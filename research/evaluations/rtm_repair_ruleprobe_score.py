"""R7343. Paired assessment of active probes, rule evidence and internal readout."""

import numpy as np
import rtm_repair_ruleprobe_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "1b079fa977fcc60d536f3c2f3a95d165d80b211151b441cc4b436e5c383e6f5b"
COMMIT = "9ae7502243413fdb3086de85ddc10122ff43b024"
DEST = src.file(7343, "score")
EPS = 1e-12
LEVELS = np.array([0.25, 0.5, 0.70, 0.95])


def summarize(groups, passed):
    # [model, environment, operation, method]
    diff = groups[..., 5, None] - groups[..., [3, 4]]
    avg = diff.mean(1)
    trust = (
        (avg.mean(1) >= 0.01 - EPS)
        & (((avg.sum(1, keepdims=True) - avg) / 7).min(1) > EPS)
        & (diff.mean(2).min(1) >= -0.01 - EPS)
        & passed[:, None]
    )
    totals = groups.mean(1)
    full = totals.mean(1, keepdims=True)
    rows = np.concatenate([full, (8 * full - totals) / 7], 1)
    scores = np.concatenate(
        [
            rows[..., :3],
            *[rows[..., i : i + 81].max(-1, keepdims=True) for i in (6, 87, 168)],
            rows[..., 249:],
        ],
        -1,
    )
    gaps = rows[..., 5, None] - scores
    ok = (
        (gaps[:, 0] >= np.array([0.03] + [0.01] * 7) - EPS)
        & (gaps[:, 1:].min(1) > EPS)
        & passed[:, None]
    )
    return {"trust": trust, "gaps": gaps, "internal": ok}


def integrate(index, f):
    prior = np.repeat(((1 - LEVELS) / 3)[:, None], 4, 1)
    prior[:, 0] = LEVELS
    w = prior[:, :, None] * np.array([0.8, 0.2])
    sign = 0.5 - index[:, 2]
    raw = f["raw"]
    ticket = 0.5 + np.einsum("ehb,mhbtj,t->metj", w, raw, sign, optimize=True)
    g = np.stack([ticket[:, :, index[:, 0] == j].mean(2) for j in range(8)], 2)
    clean = (0.5 + raw[:, 0] * sign[None, None, :, None]).sum(2)
    return {"groups": g, "correct": clean, **summarize(g, f["passed"])}


def inputs():
    if LOCK != PINS[7342]:
        raise ValueError("Changed choices")
    return io.load(src.DEST, PINS[7339])["index"], io.load(p.DEST, LOCK)


def report():
    return {
        "run": 7343,
        "registration": p.REG,
        "sources": [PINS[7339], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Groups by model, past reliability, operation, method. Correct counts for intact past with correct or swapped checks. Trust compares active vs no probe and random. Gaps by model, full or one operation omitted, off, relation, fusion, three grids and two pure signals.",
    }, integrate(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
