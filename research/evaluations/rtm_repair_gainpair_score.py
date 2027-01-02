"""R7214. Compare late fusion with a direct relation-by-episode gain grid."""

import numpy as np
import rtm_repair_gainpair_policy as p
import rtm_repair_repeatstop_policy as stop

panel, src, io, PINS = p.panel, p.src, p.io, p.PINS
DEST = p.file(7214, "score")
LOCK = "ce080cd3e7bd970c40956dc2ee9bfcf3a386723a664f37482fc0dac1aad4d3ef"
COMMIT = "9f2a085c5c232105bc93ec2944c558c31b5c7bf7"
DIRECT = (*panel.DIRECT, *range(68, 149))
EPS = 1e-12
PATH = (17, 4, 2, 2, 2, 16)


def weights(paths, mass, levels):
    if (
        paths.shape != PATH
        or paths.dtype.kind not in "iu"
        or not np.isin(paths, range(levels)).all()
        or mass.shape != (5, 5, 17)
        or (mass < 0).any()
        or not np.allclose(mass.sum(-1), 1, atol=EPS, rtol=0)
    ):
        raise ValueError("Invalid response or calibration law")
    prob = np.array([0.8, 0.2])
    shared = stop.old.cal.GRID[:, None, None]
    channels = shared * np.diag(prob) + (1 - shared) * np.outer(prob, prob)
    events = np.eye(levels)[paths].mean(2)
    partial = np.einsum(
        "iw,cab,kwabsf->icksf", stop.old.cal.MIX / 100, channels, events, optimize=True
    )
    return np.einsum("ick,icksf->icsf", mass, partial)


def points(index, votes):
    if (
        index.shape != (128, 3)
        or not np.isin(index[:, 1:], (0, 1)).all()
        or votes.shape[-1] != 128
        or not np.isin(votes, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid votes or index")
    slot = index[:, :2] @ np.array([2, 1])
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced groups")
    value = (1 + votes * (1 - 2 * index[:, 2])) / 2
    return np.stack([value[..., slot == i].mean(-1) for i in range(16)])


def rates(index, bank, state, mass, mode=None):
    prefix = (2, 4) if mode is None else (2, 4, 3)
    if (
        bank.shape[:-2] != prefix
        or state.shape != PATH
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid bank layout")
    code = state
    levels = 4
    if mode is not None:
        if mode.shape != PATH or not np.isin(mode, range(3)).all():
            raise ValueError("Invalid use mode")
        levels = 12
        code = 3 * state + mode
    selected = weights(code, mass, levels)
    hit = points(index, bank.reshape(2, levels, -1, 128))
    merged = np.einsum("icsf,smfr->sicmr", selected, hit)
    return (merged[::2] + merged[1::2]) / 2


def subsets(x):
    if len(x) != 8:
        raise ValueError("Need eight operation pairs")
    return np.stack([x.mean(0), *(np.delete(x, i, 0).mean(0) for i in range(8))])


def evaluate(index, fixed, grid, full, select, mass, passed):
    bank = np.concatenate((fixed["bank"], grid), axis=2)
    if (
        bank.shape != (2, 4, 149, 128)
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Missing direct controls or checks")
    clean = points(index, bank[:, 0]).reshape(8, 2, 2, 149).mean(1)
    prior = points(index, fixed["choice"]).reshape(8, 2, 2, 118).mean(1)
    rows = [clean]
    for state in (full, select):
        rows.append(rates(index, bank, state, mass)[:, 0].mean(1))
    pooled = subsets(np.stack(rows, axis=1))
    best = pooled[..., DIRECT].max(-1)
    best[:, 0] = np.maximum(best[:, 0], subsets(prior)[..., panel.CLEAN].max(-1))
    gaps = pooled[..., 46] - best
    accepted = (gaps[0] >= 0.01 - EPS) & (gaps[1:].min(0) > EPS) & passed
    return {
        "mean": pooled[0],
        "best": best,
        "delta": gaps,
        "accepted": accepted,
        "both": np.asarray(accepted.all()),
    }


def inputs():
    data = io.load(src.DEST, PINS[7201])
    fixed = io.load(panel.DEST, PINS[7204])
    full = io.load(stop.src.DEST, PINS[7207])["state"][..., 6, :]
    select = io.load(stop.DEST, PINS[7210])["state"][..., 1, :]
    mass = io.load(stop.old.cal.file(7160, "score"), PINS[7160])["mass"][1]
    passed = io.load(src.file(7206, "verify"), PINS[7206])["passed"]
    return data, fixed, full, select, mass, passed


def report():
    if PINS[7213] != LOCK:
        raise ValueError("Grid changed")
    grid = io.load(p.DEST, LOCK)["grid"]
    d, f, full, select, mass, passed = inputs()
    result = evaluate(d["index"], f, grid, full, select, mass, passed)
    return {
        "run": 7214,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7160, 7201, 7204, 7206, 7207, 7210, 7213)],
        "freeze": LOCK,
        "commit": COMMIT,
        "pairs": p.PAIRS,
        "layout": "Rates by clean, full inspection, selective inspection, then model and the previous 68 readers plus 81 independent gains. Best direct and d+ed gaps use all groups then each omission. Clean includes the prior 50 methods where eligible.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
