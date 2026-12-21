"""R6795. Grade the frozen attention pivot on the registered recovery requests."""

import numpy as np
import rtm_repair_cautious_data as reference
import rtm_repair_crossbody_score as old
import rtm_repair_pivot_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6795, "score")
PRIOR = ("linear", "tanh", "tangent", "tangentFit")
CONDITIONS = ("strong", "irregular")
SHAPE = (48, 2, 2, 16)


def score(margin, previous, edge):
    """The original first option has sign +1. Exact ties split the utility."""
    if (
        margin.shape != (2, 13, *SHAPE)
        or previous.shape != (2, 2, 4, *SHAPE)
        or edge.shape != SHAPE
        or not all(
            a.dtype.kind == "f" and np.isfinite(a).all()
            for a in (margin, previous, edge)
        )
        or np.max(np.abs(edge)) > 1 + 1e-12
    ):
        raise ValueError(
            "Expected finite pivot margins, prior margins and reward edges"
        )
    sign = np.sign(margin).astype(np.int8)
    np.testing.assert_array_equal(
        sign[:, src.ARMS.index("internal")], sign[:, src.ARMS.index("restored")]
    )

    def paths(action):
        return 0.61375 + 0.21375 * (action * edge).mean(axis=-4, dtype=np.float64)

    path = paths(sign)
    prior = paths(np.sign(previous))
    return {
        "edge": edge,
        "sign": sign,
        "path": path,
        "rate": path.mean(-1),
        "referencePath": prior,
        "referenceRate": prior.mean(-1),
    }


def report():
    io.load(src.file(6794, "verify"), PINS[6794])
    frozen = [PINS[6792], PINS[6793]]
    margins = []
    previous = []
    for j, name in enumerate(src.MODELS):
        packet = io.load(src.file(6792 + j, name), frozen[j])
        margins.append(packet["margin"])
        earlier = io.load(reference.file(6777 + j, "apply-" + name), PINS[6777 + j])[
            "margin"
        ]
        if earlier.shape != (2, 7, 8, 2, 48, 4, 2, 16):
            raise ValueError("Unexpected R6777/78 reference layout")
        previous.append(earlier[:, 2:6, 0, 0, :, :2])
    edge = old.targets(io.load(old.data.DEST, PINS[6672]))[0][:, :2]
    return {
        "run": 6795,
        "registration": REG,
        "sources": [PINS[n] for n in (6596, 6598, 6672, 6777, 6778, 6792, 6793, 6794)],
        "freeze": frozen,
        "models": src.MODELS,
        "arms": src.ARMS,
        "reference": PRIOR,
        "conditions": CONDITIONS,
        "layout": (
            "Edge by ticket, condition, population and path. Sign prepends model and arm. "
            "Path averages expected recovery over the 48 tickets. Rate also averages paths. "
            "ReferencePath and ReferenceRate replace arm with prior training seed and reader "
            "on the first recovery wording, always active. These earlier fits have separate "
            "compute costs and are excluded from the four primary direct controls."
        ),
    }, score(np.stack(margins), np.stack(previous), edge)


if __name__ == "__main__":
    io.save(DEST, *report())
