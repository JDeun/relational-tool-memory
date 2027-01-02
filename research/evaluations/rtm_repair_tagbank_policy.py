"""R7099. Freeze label, retrieval and text choices on the same visible requests."""

import numpy as np
import rtm_repair_tagbank_data as src
import rtm_repair_tagbank_direct as direct
from rtm_repair_casewrite_policy import margin
from rtm_repair_iodelta_policy import vote

io, PINS = src.io, src.PINS
DEST = src.file(7099, "policy")
METHODS = (
    "blank",
    "native",
    "contextual",
    *direct.NAMES,
    "pooled",
    "individual",
    "twoPassVote",
)
ONEPASS = (0, 1, 3, 4, 5, 6, 7, 8, 9)


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not (n > 0).all():
        raise ValueError("Degenerate case")
    return x / n


def projections(keys, signs):
    # Signs: state, request, support record. Each marker has unit length.
    counts = (signs == 1).sum(-1)
    if not np.array_equal(counts, (signs == -1).sum(-1)):
        raise ValueError("Unpaired memories")
    weights = signs / (2 * np.maximum(1, counts[..., None]))
    axis = np.einsum("efr,frd->efd", weights, keys[:, :4])
    mid = np.einsum("efr,frd->efd", abs(weights), keys[:, :4])
    den = (axis**2).sum(-1)
    score = ((keys[None, :, 4] - mid) * axis).sum(-1)
    return np.divide(score, den, out=np.zeros_like(score), where=den > 1e-24).clip(
        -1, 1
    )


def geometry(hidden, labels, order, variant):
    keys = unit(unit(hidden.astype(float)).mean(1))
    state = labels[:, order]
    pooled = projections(keys, state)
    by_case = []
    for v in range(2):
        active = state * (variant[order] == v)
        by_case.append(projections(keys, active))
    single = np.sum(by_case, axis=0) / np.count_nonzero(src.STATES, axis=1)[:, None]
    return pooled, single


def decisions(raw, h, labels, order, variant, group):
    if group.shape != (128,) or h.shape != (6, 5, 128):
        raise ValueError("Missing group or text scores")
    pooled, one = geometry(raw["hidden"], labels, order, variant)
    log = raw["logits"]
    m = margin(log)
    blank = np.broadcast_to(m[0], (6, 128))
    ensemble = vote(m[1:7]) + vote(h[:, 4]) + vote(pooled)
    values = np.concatenate(
        [
            np.stack([blank, m[1:7], m[8:14]], 1),
            h,
            np.stack([pooled, one, ensemble], 1),
        ],
        axis=1,
    )
    top = vote(m)
    local = np.where(group == 2, 9, 8)
    t = np.arange(128)
    checks = np.array(
        [
            abs(log[14] - log[local, t]).max(),
            abs(log[15] - log[8]).max(),
            abs(raw["ordinaryError"]).max(),
            (top[14] != top[local, t]).sum(),
            (top[15] != top[8]).sum(),
            (raw["ordinaryFirst"] != raw["ordinaryLast"]).sum(),
            (top[14] != top[8]).sum(),
            (top[8] != top[9]).sum(),
            (top[8] != top[0]).sum(),
            (top[8] != top[1]).sum(),
            (top[8] != top[7]).sum(),
        ]
    )
    return vote(values), values, top[7], checks


def report():
    data = io.load(src.DEST, PINS[7096])
    route = data["index"][:, :2]
    variant = data["historyIndex"][:, 3]
    labels = src.STATES[:, variant] * data["receipt"]
    h = np.stack(
        [
            direct.scores(data["historyExample"], data["example"], route, row)
            for row in labels
        ]
    )
    rows = []
    for j, name in enumerate(src.MODELS):
        raw = io.load(src.file(7097 + j, name), PINS[7097 + j])
        rows.append(decisions(raw, h, labels, data["order"], variant, route[:, 0]))
    choice, values, shared, checks = (
        np.stack(group) for group in zip(*rows, strict=True)
    )
    passed = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:6] == 0).all(1)
    return {
        "run": 7099,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7096, 7097, 7098)],
        "methods": METHODS,
        "layout": "Model, state, reader, request. Reader 10 combines native and neutral hidden reads and uses two pairs of passes. Its comparison is reported separately from the one-pair controls. Checks: local, restore, bypass errors and mismatches, changes after local and total reversals, differences from blank, native and shared.",
    }, {
        "choice": choice,
        "values": values,
        "shared": shared,
        "checks": checks,
        "passed": passed,
        "labels": labels,
        "pairs": np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 2]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
