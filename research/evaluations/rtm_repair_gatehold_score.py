"""R6742. Grade the held instructions only after locking both models."""

import numpy as np
import rtm_repair_crossbody_score as old
import rtm_repair_gatehold_freeze as freeze

data, io, PINS, REG = freeze.data, freeze.io, freeze.PINS, freeze.REG
DEST = data.file(6742, "score")


def metrics(sign, mask, edge, truth, priority):
    if (
        sign.shape != (2, 7, 8, 2, 48, 4, 2, 16)
        or not np.isin(sign, [-1, 0, 1]).all()
        or mask.shape != (5, 8, 2, 48)
        or mask.dtype.kind != "b"
        or truth.shape != (8, 48)
    ):
        raise ValueError("Incorrect size or action")
    out = []
    for enabled in mask:
        choose = np.where(enabled[..., None, None, None], sign, sign[:, :1])
        repair = choose[:, :, :, 0]
        right = choose[:, :, :, 1] == truth[..., None, None, None]
        loss = right[:, :1] & ~right
        rate = 0.61375 + 0.21375 * (repair * edge).mean(3)
        priority_match = repair == priority[:, None, None, None]
        out.append(
            np.stack([rate, loss.mean(3), right.mean(3), priority_match.mean(3)], -1)
        )
    result = np.stack(out, 1)
    np.testing.assert_array_equal(
        result[:, 4], np.broadcast_to(result[:, 4, :1], result[:, 4].shape)
    )
    return result


def report():
    return grade(data, freeze.policy, 6735)


def grade(data, policy, source):
    locked = io.load(data.file(source + 6, "freeze"), PINS[source + 6])
    a = io.load(data.DEST, PINS[source])
    v = io.load(policy.DEST, PINS[source + 3])
    edge, previous, priority = old.targets(io.load(old.data.DEST, PINS[6672]))
    truth = np.stack([priority] * 4 + [previous[0]] * 4)
    m = np.stack(
        [
            metrics(s, h, edge, truth, priority)
            for s, h in zip(locked["sign"], locked["active"], strict=True)
        ]
    )
    held = v["scores"][:, :, a["heldIndex"]]
    correct = (held > 0) == np.array([True, False])
    ordinary = v["scores"][:, :, a["ordinaryIndex"]]
    return {
        "run": source + 7,
        "registration": data.REG,
        "freeze": PINS[source + 6],
        "sources": [
            PINS[n] for n in (6596, 6598, 6672, source, source + 3, source + 6)
        ],
        "metrics": old.METRICS,
        "heads": freeze.HEADS,
        "gates": policy.GATES,
        "layout": "Metric by model, seed, gate, reader, style, condition, population, path, metric. Equal ticket means. Fresh averages style and path. Standalone instruction correctness by model, selective gate, language, role. Miss keeps the style axis before role. Ordinary counts after task filter and ordinaryRaw before filtering.",
    }, {
        "metric": m,
        "fresh": m.mean((4, 7)),
        "correct": correct.sum(-2),
        "miss": ~correct,
        "ordinary": locked["ordinary"].sum(-1),
        "ordinaryRaw": (ordinary > 0).sum(-1),
        "enabled": locked["active"].mean((2, 4)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
