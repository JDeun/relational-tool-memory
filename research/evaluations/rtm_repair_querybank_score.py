"""R7172. Rank the internal intervention against the registered controls."""

import numpy as np
import rtm_repair_querybank_policy as p

src, io, PINS = p.src, p.io, p.PINS
DEST = src.file(7172, "score")
LOCK = "d22dea555c91b206c26e5a4097e0887f26e6756407c1674cba232048cb27d6fc"
COMMIT = "abf581082b5167dfeb9aadb03551b4a029007748"
GAPS = (
    "off",
    "episodeOnly",
    "pastPlusU",
    "negative",
    "unattenuated",
    "lateFused",
    "lateU",
    "bestDirect",
)


def evaluate(choice, index, passed):
    if (
        choice.shape != (2, 50, 128)
        or not np.isin(choice, (-1, 0, 1)).all()
        or index.shape != (128, 3)
        or not np.isin(index[:, 1:], (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid evaluation panel")
    slot = index[:, :2] @ np.array([2, 1])
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced routes")
    if (choice[0, 9:22] != choice[1, 9:22]).any():
        raise ValueError("String-only controls differ by backbone")
    hit = np.where(choice == 0, 0.5, choice == 1 - 2 * index[:, 2])

    def gaps(keep):
        z = hit[..., keep].mean(-1)
        best = z[:, p.DIRECT].max(-1)
        return z[:, 7, None] - np.column_stack((z[:, [0, 2, 3, 4, 5, 6, 8]], best))

    delta = gaps(np.ones(128, bool))
    leave = np.stack([gaps(index[:, 0] != g) for g in range(8)])
    accepted = (
        (delta >= np.array([0.03] + [0.01] * 7)) & (leave.min(0) > 0) & passed[:, None]
    )
    return {
        "mean": hit.mean(-1),
        "group": np.stack([hit[..., index[:, 0] == g].mean(-1) for g in range(8)]),
        "language": np.stack([hit[..., index[:, 1] == l].mean(-1) for l in (0, 1)]),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
        "adopt": np.asarray(accepted.all()),
    }


def report():
    if PINS[7171] != LOCK:
        raise ValueError("Prediction lock changed")
    f = io.load(p.DEST, LOCK)
    d = io.load(src.DEST, PINS[7168])
    return {
        "run": 7172,
        "registration": p.REG,
        "sources": [PINS[7168], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": p.METHODS,
        "gaps": GAPS,
        "layout": "Query plus u minus each control. The best direct comparison is reselected per retained subset.",
    }, evaluate(f["choice"], d["index"], f["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
