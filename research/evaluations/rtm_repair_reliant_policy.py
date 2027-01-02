"""R7111. Freeze decisions from equal visible histories and a two-display ceiling."""

import numpy as np
import rtm_repair_reliant_data as src
import rtm_repair_tagbank_direct as direct
from rtm_repair_casewrite_policy import margin
from rtm_repair_iodelta_policy import vote
from rtm_repair_tagbank_policy import geometry
from rtm_repair_tiehelp_policy import weights

io, PINS = src.io, src.PINS
DEST = src.file(7111, "policy")
GAINS = (1, 4, 16, 64)
METHODS = (
    "off",
    "native",
    "early",
    "late",
    "unweighted",
    "both",
    *direct.NAMES[:4],
    "vote",
    "continuous",
    "weighted",
    "continuousTie",
    "weightedTie",
    "continuousWeak",
    "weightedWeak",
    "hybrid",
    "pooled",
    "individual",
    *(f"{site}+{gain}u" for site in ("off", "native", "early") for gain in GAINS),
)
COMPARISONS = (0, 1, *range(6, 28))
DAMAGED = ("both", "vote", "continuous", "weightedWeak", "hybrid")


def combine(text, w):
    if text.shape != (4, 128) or w.shape != (128, 4) or (w < 0).any():
        raise ValueError("Four signed channels and nonnegative weights required")
    s = vote(text)
    z = s.sum(0)
    v = (w.T * s).sum(0)
    weak = abs(z) <= 1
    c = text.sum(0)
    selective = [np.where(abs(z) <= k, y, z) for k in (0, 1) for y in (c, v)]
    trust = np.divide(v, w.sum(1), out=c.copy() / 4, where=v != 0)
    u = np.where(weak, trust, z / 4)
    return np.stack([*text, z, c, v, *selective, u])


def readers(history, example, route, receipt, hidx):
    if route.shape != (128, 2):
        raise ValueError("Only paired routes are visible")
    labels = receipt * src.STATES[:, hidx[:, 3]]
    weight = np.zeros((6, 16, 4), int)
    rows = []
    for j, row in enumerate(labels):
        if j < 4:
            weight[j] = weights(history, row, hidx)
        values = direct.scores(history, example, route, row)
        rows.append(combine(values[:4], weight[j, 2 * route[:, 0] + route[:, 1]]))
    return labels, weight, np.stack(rows)


def decisions(raw, labels, weight, rows, order, variant, group):
    if group.shape != (128,) or rows.shape != (6, 12, 128):
        raise ValueError("Incorrect shape")
    log = raw["logits"]
    m = margin(log)
    pooled, one = geometry(raw["hidden"], labels, order, variant)
    u = rows[0, -1]
    calibrated = m[:3, None, :] + np.asarray(GAINS)[None, :, None] * u
    values = np.vstack([m[:6], rows[0], pooled[0], one[0], calibrated.reshape(12, 128)])
    changes = np.concatenate([m[5:11, None], rows[:, [4, 5, 10, 11]]], axis=1)
    top = vote(m)
    local = np.where(group == 2, 6, 5)
    t = np.arange(128)
    checks = np.array(
        [
            abs(log[11] - log[local, t]).max(),
            abs(log[12] - log[5]).max(),
            abs(raw["ordinaryError"]).max(),
            (top[11] != top[local, t]).sum(),
            (top[12] != top[5]).sum(),
            (raw["ordinaryFirst"] != raw["ordinaryLast"]).sum(),
            (top[11] != top[5]).sum(),
            (top[6] != top[5]).sum(),
            (top[5] != top[3]).sum(),
            (top[5] != top[4]).sum(),
        ]
    )
    errors = np.array(
        [
            abs(raw["read"][5:11] - rows[:, :4].transpose(0, 2, 1)).max(),
            abs(raw["weight"][5:11] - weight).max(),
            abs(raw["strength"][5:11] - rows[:, -1]).max(),
            (vote(raw["strength"][5:11]) != vote(rows[:, -1])).sum(),
        ]
    )
    return (
        vote(values).astype(np.int8),
        vote(changes).astype(np.int8),
        values,
        checks,
        errors,
    )


def report():
    data = io.load(src.DEST, PINS[7108])
    route = data["index"][:, :2].copy()
    hidx = data["historyIndex"]
    labels, weight, rows = readers(
        data["historyExample"], data["example"], route, data["receipt"], hidx
    )
    result = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7109 + j, name), PINS[7109 + j])
        result.append(
            decisions(raw, labels, weight, rows, data["order"], hidx[:, 3], route[:, 0])
        )
    choice, damaged, values, checks, errors = (
        np.stack(z) for z in zip(*result, strict=True)
    )
    passed = (
        (checks[:, :3] <= 0.002).all(1)
        & (checks[:, 3:6] == 0).all(1)
        & (errors <= [1e-8, 0, 1e-8, 0]).all(1)
    )
    return {
        "run": 7111,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7108, 7109, 7110)],
        "methods": METHODS,
        "damaged": DAMAGED,
        "direct": COMPARISONS,
        "layout": "Choices by model, reader and ticket. Damaged adds a six-state axis after model. Checks for local, repair and bypass errors and mismatches, then changes vs local, full reversal, late alone and unweighted. Errors compare sparse features to GPU reads, weights, strengths and their signs. Each paired read uses both label orders.",
    }, {
        "choice": choice,
        "damaged": damaged,
        "values": values,
        "checks": checks,
        "errors": errors,
        "passed": passed,
        "weight": weight,
        "readers": rows,
        "labels": labels,
        "pairs": np.array([1] * 6 + [0] * 12 + [1] * 14),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
