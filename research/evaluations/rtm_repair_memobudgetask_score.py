"""R8222. Reallocate the 32 checks after drawing families and integrate report noise."""

import numpy as np
import rtm_repair_memobudgetask_policy as p

io, PINS = p.io, p.PINS
LOCK = "773b1187feb51162d4049943913599d73b2b0a41ff76eeffeef9ef86431449e9"
COMMIT = "f675ca17967dc9562aecdc79f4a4f4a69a605546"
DEST = p.file(8222, "score")


def allocations(rank, group):
    # Each draw is a new budget problem. Repeated rows represent repeated requests.
    if (
        rank.shape != (128, 3)
        or not np.isfinite(rank).all()
        or not np.array_equal(np.sort(group), np.repeat(np.arange(16), 8))
    ):
        raise ValueError("Invalid priorities or families")
    draw = np.random.default_rng(822104).integers(8, size=(4096, 2, 8))
    draw[:, 1] += 8
    members = np.argsort(group).reshape(16, 8)
    ids = np.vstack((np.arange(128), members[draw].reshape(4096, 128)))
    ids.sort(axis=1)
    copies = np.zeros((len(ids), 128), np.int16)
    np.add.at(copies, (np.arange(len(ids))[:, None], ids), 1)
    checked = np.zeros((len(ids), 4, 128), np.float64)
    for i, priority in enumerate(rank.T):
        pos = np.argsort(-priority[ids], axis=1, kind="stable")[:, :32]
        picks = np.take_along_axis(ids, pos, axis=1)
        np.add.at(checked[:, i], (np.arange(len(ids))[:, None], picks), 1)
    checked[:, 3] = copies / 4
    if not (checked.sum(-1) == 32).all() or np.any(checked > copies[:, None]):
        raise ValueError("Budget violation")
    return copies, checked


def compute(h, reply, target, keep, group):
    table, rank = h["table"], h["rank"]
    if (
        table.shape != (2, 128, 3, 8, 26)
        or table.dtype.kind != "b"
        or reply.shape != (2, 128)
        or not np.isin(reply, [0, 1]).all()
        or keep.shape != (2, 128, 8)
        or keep.dtype.kind != "b"
        or not (keep.sum(2) == 7).all()
        or target.shape != (128, 8)
        or not np.isin(target, [0, 1]).all()
    ):
        raise ValueError("Invalid frozen comparisons")
    good = np.all(
        (table == target[None, :, None, :, None]) | ~keep[:, :, None, :, None], axis=3
    )
    result = np.empty((2, 2, 4097, 4, 26))
    chosen = []
    for j in range(2):
        copies, checked = allocations(rank[j], group)
        chosen.append(checked[0])
        base = good[j, :, 0].astype(float)
        correct = good[j, np.arange(128), 1 + reply[j].astype(int)]
        wrong = good[j, np.arange(128), 2 - reply[j].astype(int)]
        for s, prob in enumerate((1.0, 0.75)):
            effect = prob * correct + (1 - prob) * wrong - base
            gain = (checked.reshape(-1, 128) @ effect).reshape(-1, 4, 26)
            result[s, j] = ((copies @ base)[:, None] + gain) / 128
    slot = result[..., 0, 0]
    best = result[..., 2:].max(axis=(-2, -1))
    controls = np.stack(
        [
            result[..., 3, 0],
            result[..., 1, 0],
            result[..., 2, 0],
            result[..., 0, 1],
            best,
        ],
        -1,
    )
    gaps = slot[..., None] - controls
    ci = np.quantile(gaps[:, :, 1:], [0.025, 0.975], axis=2).transpose(1, 2, 3, 0)
    passed = (gaps[:, :, 0] >= [0.02, 0.005, 0.005, 0.02, 0.02]) & (ci[..., 0] > 0)
    return {
        "rate": result[:, :, 0],
        "delta": gaps[:, :, 0],
        "interval": ci,
        "improved": passed[..., :3].all(-1),
        "internal": passed.all(-1),
        "chosen": np.stack(chosen),
        "branchPerfect": good,
    }


def report():
    if PINS.get(8221) != LOCK:
        raise ValueError("Unfrozen allocation")
    h = io.load(p.DEST, LOCK)
    z = io.load(p.p.file(8219, "score"), PINS[8219])
    return {
        "run": 8222,
        "commit": COMMIT,
        "freeze": LOCK,
        "sources": [LOCK, PINS[8219]],
        "registration": p.REG,
        "layout": "Reliable and 75%-correct checks, models, allocation strategy, reader. Exact expectations over uniform choice and errors. Each draw reallocates the budget.",
    }, compute(h, z["reply"], z["target"], z["keep"], z["group"])


if __name__ == "__main__":
    io.save(DEST, *report())
