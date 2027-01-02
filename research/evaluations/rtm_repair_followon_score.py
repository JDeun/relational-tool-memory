"""R7145. Test each registered contrast on disjoint inputs."""

import numpy as np
import rtm_repair_followon_policy as p

src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7145, "score")
LOCK = "2cdc2db8358cded34cd880966d87df527393a5ab799c3cf9b7fcd155e6e4287e"
COMMIT = "4d6fa85f3668d5fc080f1683f84c4f9ef63d3aa7"
GAPS = (
    "off",
    "early",
    "late",
    "both",
    "residualEarly",
    "uncentered",
    "ungated",
    "bestDirect",
    "bestExternalAfterEarly",
)


def evaluate(choice, index, passed):
    if (
        choice.shape != (2, 55, 128)
        or index.shape != (128, 3)
        or not np.isin(choice, [-1, 0, 1]).all()
    ):
        raise ValueError("Missing or unpaired reads")
    direct = np.array([*range(6, 18), 32])
    if not np.array_equal(choice[0, direct], choice[1, direct]):
        raise ValueError("Text control depends on model")
    scores = np.where(choice == 0, 0.5, (choice == 1 - 2 * index[:, 2]).astype(float))

    def contrast(keep):
        hits = scores[..., keep].sum(-1)
        best = hits[:, p.DIRECT].max(-1)
        proxy = hits[:, p.EXTERNAL].max(-1)
        return (
            hits[:, 47, None]
            - np.column_stack([hits[:, [0, 2, 3, 5, 48, 49, 50]], best, proxy])
        ) / keep.sum()

    delta = contrast(np.ones(128, bool))
    leave = np.stack([contrast(index[:, 0] != g) for g in range(8)])
    ok = (delta >= np.array([0.03] + [0.01] * 8)) & (leave.min(0) > 0) & passed[:, None]
    return {
        "mean": scores.mean(-1),
        "group": np.stack([scores[..., index[:, 0] == g].mean(-1) for g in range(8)]),
        "language": np.stack(
            [scores[..., index[:, 1] == k].mean(-1) for k in range(2)]
        ),
        "delta": delta,
        "leave": leave,
        "accepted": ok,
        "both": ok.all(0),
        "adopt": np.asarray(ok.all()),
    }


def report():
    if PINS[7144] != LOCK:
        raise ValueError("Changed choices")
    data = io.load(src.DEST, PINS[7141])
    fixed = io.load(p.DEST, LOCK)
    return {
        "run": 7145,
        "registration": src.REG,
        "sources": [PINS[7141], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "gaps": GAPS,
        "layout": "Accuracy in each backbone and method, conditional by operation and language. Direct maxima recomputed on each subset. All gaps use residual minus the named control.",
    }, evaluate(fixed["choice"], data["index"], fixed["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
