"""R6705. Score both sources, including those the policy never checked."""

import numpy as np
import rtm_repair_nextcheck_select as sel

src = sel.src
io = src.io
PINS = src.PINS
FREEZE = "0758a74ddf8e0d5e8019cc44789146e773560a7b"
DEST = src.file(6705, "score")


def spacing(selected):
    if selected.ndim < 2 or not np.isin(selected, [-1, 0, 1]).all():
        raise ValueError("Invalid checks")
    length = selected.shape[-1]
    count = np.empty((*selected.shape[:-1], 2), int)
    gap = np.empty_like(count)
    for j in (0, 1):
        chosen = selected == j
        count[..., j] = chosen.sum(-1)
        last = np.maximum.accumulate(np.where(chosen, np.arange(length), -1), axis=-1)
        gap[..., j] = (np.arange(length) - last).max(-1)
    return count, gap


def transitions(p, square, onset, end):
    """Measure the focal source in the recovery scenario at each path's own clock."""
    if (
        p.ndim != 5
        or p.shape != square.shape
        or p.shape[-1] != 2
        or p.shape[1:3] != onset.shape
        or onset.shape != end.shape
        or (onset < 1).any()
        or (end - onset < 48).any()
        or (end > p.shape[-2] - 48).any()
        or not np.isfinite(p).all()
        or not np.isfinite(square).all()
    ):
        raise ValueError("Incomplete transitions")
    focus = (np.arange(p.shape[2]) % 2)[None, None, :, None, None]
    q = np.take_along_axis(p, focus, axis=-1)[..., 0]
    error = np.take_along_axis(square, focus, axis=-1)[..., 0]
    out = []
    steps = np.arange(p.shape[-2])
    for start, stop, direction in (
        (onset, end, 1),
        (end, np.full_like(end, len(steps)), -1),
    ):
        active = (steps >= start[..., None]) & (steps < stop[..., None])
        desired = direction * (q - 0.5) > 0
        hit = active & desired
        missing = ~hit.any(-1)
        lag = np.where(missing, stop, hit.argmax(-1)) - start
        prior = np.take_along_axis(desired, (start - 1)[None, ..., None], axis=-1)[
            ..., 0
        ]
        loss = np.take_along_axis(
            error, (start[..., None] + np.arange(48))[None], axis=-1
        ).mean(-1)
        out.append(np.stack([loss, lag, missing, prior], -1))
    return np.stack(out, axis=1)


def report():
    world = io.load(src.file(6703, "stream"), PINS[6703])
    u = io.load(src.file(6704, "predict"), PINS[6704])
    count, gap = spacing(u["selected"])
    if (count.sum(-1) != 360).any():
        raise ValueError("Unequal budget")
    p = u["belief"]
    square = np.square(p - world["damage"])
    switch = transitions(p[:, 1], square[:, 1], world["onset"], world["end"])
    return {
        "run": 6705,
        "registration": src.REG,
        "selection": PINS[6702],
        "freeze": PINS[6704],
        "commit": FREEZE,
        "sources": [PINS[k] for k in (6441, 6596, 6702, 6703, 6704)],
        "rules": src.RULES,
        "layout": "Rule, scenario, population, path. Brier averages both sources and all pre-check requests. Count and longest unchecked interval include both edges per source. Reward adds a leading reader axis. Switch replaces scenario with onset or normalization and appends first 48 focal Brier, strict crossing lag capped at phase length, miss, and already in target state on preceding request.",
    }, {
        "reward": sel.payoff(world, u["action"]),
        "brier": square.mean((-2, -1)),
        "switch": switch,
        "count": count,
        "gap": gap,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
