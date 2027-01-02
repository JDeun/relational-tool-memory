"""R7180. Make deployable threshold choices before computing privileged ceilings."""

import numpy as np
import rtm_repair_querybank_policy as panel

io, PINS = panel.io, panel.PINS
REG = "a7ff5fb2266799b0d8e0378e8e1f7f12ba3248f5"
THRESHOLDS = np.arange(9) / 8


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-querylimit-{label}.json"


DEST = file(7180, "policy")


def schedule(choices, u):
    if (
        choices.shape != (2, 50, 128)
        or u.shape != (128,)
        or not (abs(u) <= 1).all()
        or not np.isin(choices, (-1, 0, 1)).all()
    ):
        raise ValueError("Invalid choices or relation score")
    selected = abs(u)[None] <= THRESHOLDS[:, None]
    return selected, np.where(
        selected[None], choices[:, None, 7], choices[:, None, 8]
    ).astype(np.int8)


def active_rows(raw):
    pair = raw["episode"][7, :, :, 0]
    if pair.shape != (128, 2) or not np.isfinite(pair).all():
        raise ValueError("Invalid episode evidence")
    active = (pair != 0).any(-1)
    a, b = raw["logits"][[7, 11]].astype(float)
    drift = np.abs(a - b).max(axis=(-1, -2))
    if (drift[~active] != 0).any():
        raise ValueError("Unchanged evidence produced different logits")
    return active, drift


def report():
    fixed = io.load(panel.DEST, PINS[7171])
    u = fixed["readers"][0, -1]
    selected, decision = schedule(fixed["choice"], u)
    rows = [
        active_rows(io.load(panel.src.file(7169 + j, name), PINS[7169 + j]))
        for j, name in enumerate(panel.src.MODELS)
    ]
    active, drift = (np.stack(x) for x in zip(*rows, strict=True))
    return {
        "run": 7180,
        "registration": REG,
        "sources": [PINS[n] for n in (7169, 7170, 7171)],
        "thresholds": THRESHOLDS.tolist(),
        "layout": "Switch on abs(u) using the string-only score available before the forward pass. Active marks nonzero episode retrieval on at least one display. Drift compares the two-layer write with the same late u.",
    }, {"selected": selected, "decision": decision, "active": active, "drift": drift}


if __name__ == "__main__":
    io.save(DEST, *report())
