"""R7061. Test equal-support readers and reliability gates under a format shift."""

import numpy as np
import rtm_repair_aliasbind_score as prior
import rtm_repair_casetransfer_policy as policy
from rtm_repair_casewrite_score import CORRUPTION, evaluate

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(7061, "score")
COMMIT = "5ad9e6b244b024aabf5630ebad41beebe5642d37"
LOCK = "4d9c074cafb039906fa53564c6b22c8f586815ed59facd6f8d513b7662b46e70"


def compare(rate, index, passed, gate):
    if gate.shape != (5, 2, 2, 8) or gate.dtype != np.bool_:
        raise ValueError("Expected gate by corruption, model, method and group")
    groups = index[:, 0]
    on = rate[..., [0, 2], :]
    off = rate[..., 1:2, :]
    adaptive = np.where(gate[..., groups], on, off)

    def primary(x):
        return x[1, 1].mean((0, -1))

    gate_delta = primary(adaptive) - np.maximum(primary(off), primary(on))

    def gap(avg):
        return np.stack(
            [avg[..., 0] - avg[..., 1], avg[..., 0] - avg[..., 1:8].max(-1)], axis=-1
        )

    main = rate[1, 1]
    gaps = gap(main.mean(-1))
    delta = gaps[0]
    leave = np.stack([gap(main[0][..., groups != g].mean(-1)) for g in range(8)])
    accepted = (
        passed[:, None]
        & (delta >= np.array([0.02, 0.01]) - 1e-12)
        & (leave.min(0) > 1e-12)
    )
    return {
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "useful": accepted[:, 0].all(),
        "unique": accepted[:, 1].all(),
        "adaptive": adaptive,
        "gateDelta": gate_delta,
        "gateAccepted": passed[:, None] & (gate_delta >= 0.01 - 1e-12),
        "byCorruption": gaps,
        "byLanguage": np.stack(
            [main[..., index[:, 1] == lang].mean(-1) for lang in range(2)]
        ),
    }


def report():
    if PINS[7060] != LOCK:
        raise ValueError("Decisions changed")
    old = io.load(prior.DEST, PINS[7040])
    data = io.load(src.DEST, PINS[7057])
    fixed = io.load(policy.DEST, LOCK)
    rate = evaluate(fixed["choice"], data["index"], old["joint"], old["miss"])
    out = {
        "rate": rate,
        "mean": rate.mean(-1),
        "corruption": CORRUPTION,
        "perfectRole": 1 - old["miss"],
        **compare(rate, data["index"], fixed["passed"], fixed["gate"]),
    }
    return {
        "run": 7061,
        "registration": src.REG,
        "sources": [PINS[n] for n in (7040, 7057, 7060)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": policy.NAMES,
        "rules": prior.RULES,
        "layout": "R7055 rate axes. Primary q=.05 with conflict inspection and clean cases. Deltas vs blankFit and best of readers 1..7. Adaptive switches insideFit and directFit separately to blankFit, gateDelta averaged over corruption and tickets vs best fixed strategy. PerfectRole assumes two extra canonical evaluations with structured inputs, same orientation estimate.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
