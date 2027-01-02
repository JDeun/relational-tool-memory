"""R6662. Joint transfer and retention requirements for a new activation filter."""

import numpy as np
import rtm_repair_orderprobe_replay as replay

io = replay.io
PINS = replay.PINS
data = replay.data
DEST = data.file(6662, "decision")


def report():
    gate = io.load(replay.acc.gate.DEST, PINS[6658])
    z = io.load(replay.acc.DEST, PINS[6659])
    u = io.load(replay.DEST, PINS[6660])
    check = io.load(data.file(6661, "verify"), PINS[6661])
    if any(v.max() > 1.0e-12 for k, v in check.items() if k.endswith("Error")):
        raise ArithmeticError("Replay mismatch")
    m = replay.old.MAIN
    act = u["vsAction"][:, :, 0, m, :2] >= -0.001 - 1.0e-12
    reduce = u["vsLoss"][:, :, 0, m, :2] >= 0.05 - 1.0e-12
    cell = np.stack([act, reduce, act & reduce], -1)
    harm = u["lost"][:, :, 0, m] <= 0.01 + 1.0e-12
    limits = u["passed"][:, :, 0, :2]
    # A positive task filter on an ordinary prompt is unresolved, not a free pass.
    clear = u["ordinaryUpper"] == 0
    allcheck = np.column_stack(
        (
            z["passed"],
            cell.all((1, 2, 3, 4)),
            limits.all((1, 2, 3)),
            harm.all((1, 2, 3)),
            clear,
        )
    )
    return {
        "run": 6662,
        "registration": data.REG,
        "freeze": replay.acc.FREEZE,
        "sources": [PINS[i] for i in (6658, 6659, 6660, 6661)],
        "checks": [
            "role",
            "trigram",
            "old",
            "joint",
            "off",
            "direct",
            "fixed",
            "literal",
            "ordinaryClear",
        ],
        "layout": "Cell counts compare R6648 guard with new activation against R6648 guard with prior activation in 8 cells per model. Same-gate previous internal screen reported separately. Tokens cover both displays for 68 unique instructions. This is not a deployment test.",
    }, {
        "checks": allcheck,
        "cell": cell.sum((1, 2, 3)),
        "same": u["screen"][:, :, 0, :2].all(-1).sum((1, 2, 3)),
        "adoptCells": limits.sum((1, 2, 3)),
        "tokens": gate["tokens"].sum(1),
        "transfer": np.array(z["passed"].all()),
        "pass": np.array(allcheck.all()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
