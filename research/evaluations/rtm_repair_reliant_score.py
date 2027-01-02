"""R7112. Fixed two-site contrasts and historical reliability replication."""

import numpy as np
import rtm_repair_reliant_policy as p

src = p.src
io, PINS = p.io, p.PINS
DEST = src.file(7112, "score")
LOCK = "77a32f93e11fcc5a4cdde57a9133e32b9e9f328eba553afa24a42cae2fe00875"
COMMIT = "e9c033313838af6519b528684e8f358ddc953212"
GAPS = (
    "weightedWeak-vote",
    "both-off",
    "both-early",
    "both-late",
    "both-unweighted",
    "both-bestDirect",
    "both-bestExternalAfterEarly",
)
MINIMUM = np.array([0.02, 0.03, 0.01, 0.01, 0.01, 0.01, 0.01])


def evaluate(choice, damaged, index, passed):
    if (
        choice.shape != (2, 32, 128)
        or damaged.shape != (2, 6, 5, 128)
        or index.shape != (128, 3)
        or not np.isin(choice, [-1, 0, 1]).all()
        or not np.isin(damaged, [-1, 0, 1]).all()
        or not np.array_equal(damaged[:, 0], choice[:, [5, 10, 11, 16, 17]])
        or not np.array_equal(choice[0, 6:18], choice[1, 6:18])
    ):
        raise ValueError("Unpaired or missing decisions")
    truth = 1 - 2 * index[:, 2]
    hit = (1 + truth * choice) / 2
    replay = (1 + truth * damaged) / 2

    def gaps(keep):
        a = hit[..., keep].sum(-1)
        b = a[:, 5]
        direct = a[:, p.COMPARISONS].max(-1)
        return (
            np.stack(
                [
                    a[:, 16] - a[:, 10],
                    b - a[:, 0],
                    b - a[:, 2],
                    b - a[:, 3],
                    b - a[:, 4],
                    b - direct,
                    b - a[:, 28:].max(-1),
                ],
                1,
            )
            / keep.sum()
        )

    delta = gaps(np.ones(128, bool))
    leave = np.stack([gaps(index[:, 0] != g) for g in range(8)])
    accepted = (delta >= MINIMUM - 1e-12) & (leave.min(0) > 1e-12) & passed[:, None]
    dif = hit[:, 5, None] - hit
    rev = replay.mean(-1)
    return {
        "hit": hit,
        "mean": hit.mean(-1),
        "ties": (choice == 0).sum(-1),
        "changes": (choice != choice[:, 5, None]).sum(-1),
        "gains": np.maximum(dif, 0).sum(-1),
        "losses": np.maximum(-dif, 0).sum(-1),
        "byLanguage": np.stack([hit[..., index[:, 1] == k].mean(-1) for k in range(2)]),
        "byGroup": np.stack([hit[..., index[:, 0] == k].mean(-1) for k in range(8)]),
        "stateHit": replay,
        "stateMean": rev,
        "repair": np.stack(
            [rev[:, 0], rev[:, 2:4].mean(1), rev[:, 1], rev[:, 4:].mean(1)], 1
        ),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
        "adopt": np.asarray(accepted[:, 1:].all()),
    }


def report():
    if PINS[7111] != LOCK:
        raise ValueError("Changed frozen choices")
    data = io.load(src.DEST, PINS[7108])
    fixed = io.load(p.DEST, LOCK)
    return {
        "run": 7112,
        "registration": src.REG,
        "sources": [PINS[7108], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "methods": p.METHODS,
        "damaged": p.DAMAGED,
        "gaps": GAPS,
        "thresholds": MINIMUM.tolist(),
        "layout": "Normal accuracies and selected damaged readers. Positive and negative hit differences of both vs each method are counted separately. Repair is clean, one reversed on average, both reversed, known damaged input suspended. Each omitted group reselects the best control from the retained rows. The first contrast tests text replication independently of adopting the two-site write.",
    }, evaluate(fixed["choice"], fixed["damaged"], data["index"], fixed["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
