"""R7136. Test each registered contrast on disjoint inputs."""

import numpy as np
import rtm_repair_freshtrust_policy as p

src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7136, "score")
LOCK = "b3cdcbdc00acb82e4aaa8b98d5fee5f347a7bf0db33b3a1524bc9ddc29b4b30e"
COMMIT = "89796251334628a272b506642fd7d89e3ff16347"
GAPS = (
    "learned-BestText",
    "both-off",
    "both-early",
    "both-late",
    "both-unweighted",
    "both-legacyBoth",
    "both-legacyLate",
    "both-bestDirect",
    "both-bestExternalAfterEarly",
)


def evaluate(choice, index, passed):
    if (
        choice.shape != (2, 47, 128)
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
            np.column_stack(
                [
                    hits[:, 32] - hits[:, 6:18].max(-1),
                    hits[:, 5, None] - hits[:, [0, 2, 3, 4, 33, 34]],
                    hits[:, 5] - best,
                    hits[:, 5] - proxy,
                ]
            )
            / keep.sum()
        )

    delta = contrast(np.ones(128, bool))
    leave = np.stack([contrast(index[:, 0] != g) for g in range(8)])
    ok = (
        (delta >= np.array([0.01, 0.03] + [0.01] * 7))
        & (leave.min(0) > 0)
        & passed[:, None]
    )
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
        "adopt": np.asarray(ok[:, 1:].all()),
    }


def report():
    if PINS[7135] != LOCK:
        raise ValueError("Changed choices")
    data = io.load(src.DEST, PINS[7132])
    fixed = io.load(p.DEST, LOCK)
    return {
        "run": 7136,
        "registration": src.REG,
        "sources": [PINS[7132], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "gaps": GAPS,
        "layout": "Accuracy in each backbone and method, conditional by operation and language. Direct maxima recomputed on each subset. Overall adoption excludes the standalone readout test.",
    }, evaluate(fixed["choice"], data["index"], fixed["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
