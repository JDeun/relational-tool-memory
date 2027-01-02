"""R7367. Evaluate bidirectional transfer and paired changes against pure signal votes."""

import numpy as np
import rtm_repair_ruletransfer_policy as p

io, PINS = p.io, p.PINS
LOCK = "d0c86a5fa040ac6427ef9fc27ae1134aaaacfadb77475973d73e2272873dc0ea"
COMMIT = "96f43614751ae31e28f8b34362a595af5e68eada"
DEST = p.file(7367, "score")
EPS = p.EPS


def transfer(groups, f):
    target = groups[::-1].mean(2)
    selected = np.take_along_axis(target, f["choice"][:, :, None, :], axis=3)
    by_group = np.swapaxes(target[..., 3, None] - selected, 2, 3)
    full = by_group.mean(3, keepdims=True)
    gap = np.concatenate([full, (8 * full - by_group) / 7], 3)
    winner = (gap[..., 0] >= 0.01 - EPS) & (gap[..., 1:].min(3) > EPS)
    values = target.mean(2)
    internal = values[..., 3, None, None]
    v = values[..., None, 6:]
    mask = f["short"]
    bounds = np.stack(
        [
            np.where(mask, v, np.inf).min(-1),
            np.where(mask, v, -np.inf).max(-1),
            mask.sum(-1),
            (mask & (v >= internal - EPS)).sum(-1),
        ],
        -1,
    )
    return {"gap": gap, "passed": winner, "bounds": bounds}


def paired(idx, raw, mix):
    slot = idx[:, :2] @ np.array([2, 1])
    weight = mix.sum(2)[:, slot]
    delta = (raw[:, :, 0, :, 3] - raw[:, :, 0, :, 250]) * (0.5 - idx[:, 2])
    changes = np.stack([np.maximum(delta, 0), np.maximum(-delta, 0)], -1)
    tickets = np.einsum("eth,mhtk->metk", weight, changes)
    return np.stack([tickets[:, :, idx[:, 0] == g].mean(2) for g in range(8)], 2)


def inputs():
    if LOCK != PINS[7366]:
        raise ValueError("Changed selection")
    idx = [
        io.load(source.DEST, PINS[n])["index"]
        for source, n in ((p.fresh.src.archive, 7339), (p.fresh.src, 7354))
    ]
    votes = [
        io.load(p.original.p.DEST, PINS[7351])["raw"],
        io.load(p.fresh.p.DEST, PINS[7357])["raw"][0],
    ]
    return *p.inputs(), io.load(p.DEST, LOCK), idx, votes


def report():
    g, mix, f, idx, votes = inputs()
    change = np.stack(
        [paired(i, r, m) for i, r, m in zip(idx, votes, mix, strict=True)]
    )
    return {
        "run": 7367,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (7339, 7351, 7352, 7354, 7357, 7358, 7366)],
        "layout": "Gaps by source panel, backbone, choice and all or omitted group on opposite panel. Bounds min max count and count matching internal. Change by evaluated panel, model, environment, group, positive or negative contribution vs direct combined signal.",
    }, {**transfer(g, f), "change": change}


if __name__ == "__main__":
    io.save(DEST, *report())
