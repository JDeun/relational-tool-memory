"""R7100. Compare contextual writes against the disabled, shared, and direct controls."""

import numpy as np
import rtm_repair_tagbank_policy as policy

src = policy.src
io, PINS = src.io, src.PINS
DEST = src.file(7100, "score")
LOCK = "f432b797d10ba560935b04f0d8974c627939e7b445251a123bd14084399b98f3"
COMMIT = "134293aea7a7981efff6741456add564b98bbc8e"


def evaluate(choice, shared, index, passed):
    if (
        choice.shape != (2, 6, 11, 128)
        or shared.shape != (2, 128)
        or not np.isin(choice, (-1, 0, 1)).all()
        or not np.isin(shared, (-1, 0, 1)).all()
    ):
        raise ValueError("Expected complete frozen decisions")
    target = 1 - 2 * index[:, 2]
    hit = 0.5 + 0.5 * choice * target
    shared_hit = 0.5 + 0.5 * shared * target

    def gaps(keep):
        mean = hit[:, 0][..., keep].mean(-1)
        best = mean[:, policy.ONEPASS].max(-1)
        union = np.maximum(best, mean[:, 10])
        return mean[:, 2, None] - np.stack(
            [mean[:, 0], shared_hit[:, keep].mean(-1), union, best, mean[:, 1]], 1
        )

    all_rows = gaps(np.ones(128, bool))
    drop = np.stack([gaps(index[:, 0] != g) for g in range(8)])
    accepted = (
        passed[:, None]
        & (all_rows >= np.array([0.03, 0.01, 0.01, 0.01, 0.01]) - 1e-12)
        & (drop.min(0) > 1e-12)
    )
    avg = hit.mean(-1)
    partial = avg[:, 2:4].mean(1)
    withheld = avg[:, 4:6].mean(1)
    repair = np.stack([avg[:, 0], partial, avg[:, 1], withheld], 1)
    return {
        "hit": hit,
        "sharedHit": shared_hit,
        "mean": avg,
        "byLanguage": np.stack([hit[..., index[:, 1] == k].mean(-1) for k in range(2)]),
        "byGroup": np.stack([hit[..., index[:, 0] == g].mean(-1) for g in range(8)]),
        "delta": all_rows[:, :3],
        "leave": drop[:, :, :3],
        "additional": all_rows[:, 3:],
        "extraLeave": drop[:, :, 3:],
        "accepted": accepted,
        "both": accepted.all(0),
        "repair": repair,
        "ties": (choice == 0).sum(-1),
    }


def report():
    if PINS[7099] != LOCK:
        raise ValueError("Changed decisions")
    data = io.load(src.DEST, PINS[7096])
    fixed = io.load(policy.DEST, LOCK)
    return {
        "run": 7100,
        "registration": src.REG,
        "sources": [PINS[i] for i in (7096, 7099)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": policy.METHODS,
        "layout": "Accuracy by backbone, state, reader and request. Primary gaps from blank, shared and strongest comparison including the two-pass vote. Additional gaps vs best at most one pair of passes and native alone. Repair columns: correct or fully repaired, one corrupted, both corrupted, one suspended. Error position is given for suspension.",
    }, evaluate(fixed["choice"], fixed["shared"], data["index"], fixed["passed"])


if __name__ == "__main__":
    io.save(DEST, *report())
