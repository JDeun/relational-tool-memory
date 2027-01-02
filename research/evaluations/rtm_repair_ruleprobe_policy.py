"""R7342. Freeze matched program, case and hidden-write predictions."""

import numpy as np
import rtm_repair_gainpair_policy as gain
import rtm_repair_ruleprobe_data as src
from rtm_repair_reliant_audit import _routes
from rtm_repair_reweigh_check import _ORIENTATIONS
from rtm_repair_reweigh_check import read as base_read

io, PINS, REG = src.io, src.PINS, src.REG
SOURCES = (7339, 7340, 7341)
DEST = src.file(7342, "policy")


def read(data, hidden):
    _, receipt = _routes(data)
    d, part, case, labels = base_read(data, hidden)
    source = [0, 1, 2, 3, 4] + [5, 6, 7, 8] * 6 + [13, 14]
    d, part, case, labels = (x[source] for x in (d, part, case, labels))
    rows = np.tile(receipt, (31, 1, 1))
    rows[1:29] *= np.tile(_ORIENTATIONS, (7, 2))[:, None]
    rows[29, 4:6] *= -1
    display = np.array([1, -1], np.int8)
    history = d[..., None] * display + case * (1 - abs(d[..., None]))
    history[0] = 0
    score = data["score"]
    role = score[3, (data["index"][:, 0] == 2).astype(int), np.arange(128)]
    z = np.concatenate(
        [np.zeros((9, 128)), *score[[0, 2, 3, 6, 5]], role[None], score[3, :1]]
    )
    rule = z[..., None] * display
    signal = rule + (1 - abs(rule)) * history
    return {
        "drop": d,
        "labels": labels,
        "receipt": rows.reshape(31, 64),
        "part": part,
        "case": case[..., None],
        "signal": signal[..., None],
        "rule": rule[..., None],
    }


def bank(data, x):
    neutral = read(data, x["hidden"])
    d = neutral["drop"][1:5]
    f = (neutral["signal"][5:9, :, 0, 0] - neutral["signal"][5:9, :, 1, 0]) / 2
    base = gain.base.margin(x["logits"])
    g, h = np.array(gain.PAIRS).T

    def grid(a, b):
        return base[0, :, None] + a[..., None] * g + b[..., None] * h

    votes = []
    for random, active in ((13, 17), (25, 21)):
        z = neutral["rule"][active : active + 4, :, 0, 0]
        rest = (1 - abs(z)) * f
        internal = np.stack(
            [
                np.broadcast_to(base[0], d.shape),
                *(base[i : i + 4] for i in (1, 5, 9, random, active)),
            ],
            -1,
        )
        raw = np.concatenate(
            [
                internal,
                grid(d, f - d),
                grid(z, rest),
                grid(z, f),
                z[..., None],
                (z + rest)[..., None],
            ],
            axis=-1,
        )
        votes.append(gain.base.vote(raw).astype(np.int8))
    return np.stack(votes, axis=1)


def checks(data, x):
    logits = x["logits"].astype(float)
    if logits.shape != (31, 128, 2, 2) or x["ordinaryError"].shape != (24,):
        raise ValueError("Missing controls")
    local = logits[17 + (data["index"][:, 0] == 2), np.arange(128)]

    def vote(v):
        return gain.base.vote(gain.base.margin(v))

    return np.array(
        [
            abs(logits[29] - local).max(),
            abs(logits[30] - logits[17]).max(),
            x["ordinaryError"].max(),
            x["liveError"].max(),
            np.count_nonzero(vote(logits[29]) != vote(local)),
            np.count_nonzero(vote(logits[30]) != vote(logits[17])),
            np.count_nonzero(x["ordinaryFirst"] != x["ordinaryLast"]),
            np.count_nonzero(x["liveFirst"] != x["liveLast"]),
        ]
    )


def inputs():
    data = io.load(src.DEST, PINS[7339])
    raws = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7340)]
    return data, raws


def report():
    data, raws = inputs()
    physical = np.stack([checks(data, x) for x in raws])
    return {
        "run": 7342,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "pairs": gain.PAIRS,
        "layout": "Raw by model, history sign, probe swapped, request and method. Off, relation, fusion, no probe, random, active, 81 each on d and f-d, z and (1-|z|)f, z and f, then pure z and pure combined signal.",
    }, {
        "raw": np.stack([bank(data, x) for x in raws]),
        "checks": physical,
        "passed": (physical[:, :4] <= 0.002).all(1) & (physical[:, 4:] == 0).all(1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
