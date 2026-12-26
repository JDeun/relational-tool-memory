"""R7069. Compare internal difference writes with readers of the same three scores."""

import numpy as np
import rtm_repair_iodelta_data as src
from rtm_repair_casewrite_policy import margin
from rtm_repair_roletrust_policy import fit


def vote(x):
    return np.where(abs(x) <= 1e-12, 0, np.sign(x))


io, PINS = src.io, src.PINS
DEST = src.file(7069, "policy")
METHODS = (
    "insideFit",
    "directFit",
    "directInteraction",
    "blank",
    "difference",
    "output",
    "whole",
    "character",
    "write",
    "writeWhole",
)


def prefix(x, y):
    return next(
        (i for i, (a, b) in enumerate(zip(x, y, strict=False)) if a != b),
        min(len(x), len(y)),
    )


def feature(text):
    _, x, _, y, _ = text.splitlines()[2].split("`")
    if not x or not y:
        raise ValueError("Empty example")
    common = sum(min(x.count(a), y.count(a)) for a in set(x))
    stats = np.array(
        [
            len(x),
            len(y),
            common,
            prefix(x, y),
            prefix(x[::-1], y[::-1]),
            sum(map(str.isdigit, x)),
            sum(map(str.isdigit, y)),
        ],
        float,
    )
    stats /= len(x) + len(y)
    return stats / np.linalg.norm(stats)


def visible(data, query, slots):
    values = np.stack([feature(p) for p in data["history"][:, 0]])
    x = np.stack([feature(p) for p in query[:, 0]])
    lookup = data["historyIndex"][:, 0] * 2 + data["historyIndex"][:, 1]
    assigned = lookup[None] == np.arange(16)[:, None]
    if (assigned.sum(1) != 4).any() or np.any(assigned.astype(int) @ data["receipt"]):
        raise ValueError("Unbalanced support")
    idx = 2 * slots[:, 0] + slots[:, 1]
    mid = (assigned @ values)[idx] / 4
    direction = ((assigned * data["receipt"]) @ values)[idx] / 4
    den = (direction**2).sum(1)
    z = np.divide(
        ((x - mid) * direction).sum(1), den, out=np.zeros(len(x)), where=den > 1e-24
    )
    return z.clip(-1, 1)


def design(blank, written, scores, h):
    s = scores[:, 0]
    basic = np.column_stack((blank, scores, h))
    inside = basic.copy()
    inside[:, 0] = written
    extra = np.column_stack((basic, blank * abs(s), s * abs(blank)))
    return inside, basic, extra


def train(raw, index, h):
    clean = margin(raw["calibrationLogits"])
    inputs = design(*clean, raw["calibrationScore"][1], h)
    target = 1 - 2 * index[:, 2]
    beta = np.zeros((8, 3, 7))
    for g in range(8):
        use = index[:, 0] != g
        if use.sum() != 56:
            raise ValueError("Missing held-out calibration group")
        for j, x in enumerate(inputs):
            beta[g, j, : x.shape[1]] = fit(x[use], target[use])
    return beta


def decisions(raw, groups, h, beta):
    if groups.shape != (64,):
        raise ValueError("Only group IDs are allowed")
    y = margin(raw["logits"])
    values = []
    top = []
    for k in range(1, 6):
        sign = np.where((k == 2) | ((k == 4) & (groups == 4)), -1, 1)
        scores = raw["score"][k]
        fields = design(y[0], y[k], scores, h * sign)
        fitted = [
            (x * beta[groups, j, : x.shape[1]]).sum(-1) for j, x in enumerate(fields)
        ]
        top.append(vote(fitted[0]))
        if k in (1, 2):
            values.append(
                np.stack([*fitted, y[0], *scores.T, h * sign, y[k], y[k + 5]])
            )
    top = np.stack(top)
    values = np.stack(values)
    ref = np.where(groups == 4, 2, 1)
    ids = np.arange(64)
    log = raw["logits"]
    checks = np.array(
        [
            abs(log[[3, 5]] - log[1]).max(),
            abs(log[4] - log[ref, ids]).max(),
            abs(raw["ordinaryError"]).max(),
            (top[[2, 4]] != top[0]).sum(),
            (top[3] != top[ref - 1, ids]).sum(),
            (raw["ordinaryFirst"] != raw["ordinaryLast"]).sum(),
            (top[3] != top[0]).sum(),
            (top[0] != top[1]).sum(),
            (vote(y[0]) != vote(y[1])).sum(),
            (vote(y[1]) != vote(y[6])).sum(),
        ]
    )
    return vote(values), values, checks


def report():
    data = io.load(src.DEST, PINS[7066])
    group = data["index"][:, 0]
    h = visible(data, data["prompt"], data["index"][:, :2])
    old = visible(data, data["calibration"], data["calibrationIndex"][:, :2])
    rows = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7067 + j, name), PINS[7067 + j])
        beta = train(raw, data["calibrationIndex"], old)
        rows.append((*decisions(raw, group, h, beta), beta))
    choice, values, checks, weights = (np.stack(x) for x in zip(*rows, strict=True))
    passed = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:6] == 0).all(1)
    return {
        "run": 7069,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7066, 7067, 7068)],
        "methods": METHODS,
        "layout": "Backbone, clean/inverted, reader, request. Three coefficient sets padded to width seven. Checks cover restored, local and ordinary errors, three choice violations, local and full sensitivity, raw write differences from disabled and whole.",
    }, {
        "choice": choice,
        "values": values,
        "character": h,
        "calibrationCharacter": old,
        "beta": weights,
        "checks": checks,
        "passed": passed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
