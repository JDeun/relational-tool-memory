"""R7181. Separate feasible threshold decisions from per-ticket oracle ceilings."""

import numpy as np
import rtm_repair_querylimit_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7181, "score")
LOCK = "aa54bb1cd4fa3d2c50452aa1dba0d51eb5a532f2ff0d7dace41bd3629505ab79"
COMMIT = "abf581082b5167dfeb9aadb03551b4a029007748"
GAPS = ("lateU", "queryPlusU", "bestDirect")
BOUNDS = ("switch", "switchDirectionOrGate", "plusLateFusion", "anyActiveMagnitude")


def evaluate(choice, decision, active, index, passed):
    if (
        choice.shape != (2, 50, 128)
        or decision.shape != (2, 9, 128)
        or active.shape != (2, 128)
        or active.dtype.kind != "b"
        or index.shape != (128, 3)
        or not np.isin(choice, (-1, 0, 1)).all()
        or not np.isin(decision, (-1, 0, 1)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid gate panel")
    if not np.array_equal(
        np.sort(index[:, :2] @ np.array([2, 1])), np.repeat(np.arange(16), 8)
    ):
        raise ValueError("Unbalanced panel")
    if ((choice[:, 7] != choice[:, 8]) & ~active).any():
        raise ValueError("Decision changed without a write")
    truth = 1 - 2 * index[:, 2]
    hit = np.where(choice == 0, 0.5, choice == truth)
    actual = np.where(decision == 0, 0.5, decision == truth)
    sets = [[8, 7], [8, 7, 4, 5], [8, 7, 4, 5, 6]]
    bounds = np.stack(
        [*(hit[:, s].max(1) for s in sets), np.where(active, 1.0, hit[:, 8])], axis=1
    )
    if (bounds[:, 0, None] < actual).any():
        raise ValueError("Feasible choice outperformed its oracle")

    def contrasts(keep):
        counts = hit[..., keep].sum(-1)
        best = counts[:, p.panel.DIRECT].max(1)
        primary = actual[:, 4, keep].sum(-1)
        return (
            primary[:, None] - np.column_stack((counts[:, 8], counts[:, 7], best))
        ) / keep.sum(), (bounds[..., keep].sum(-1) - best[:, None]) / keep.sum()

    delta, gap = contrasts(np.ones(128, bool))
    leave, other = (
        np.stack(x)
        for x in zip(*(contrasts(index[:, 0] != g) for g in range(8)), strict=True)
    )
    accepted = (delta >= 0.01) & (leave.min(0) > 0) & passed[:, None]
    return {
        "mean": actual.mean(-1),
        "delta": delta,
        "leave": leave,
        "accepted": accepted,
        "both": accepted.all(0),
        "upper": bounds.mean(-1),
        "boundGap": gap,
        "boundLeave": other,
    }


def report():
    if PINS[7180] != LOCK:
        raise ValueError("Changed gate predictions")
    fixed = io.load(p.DEST, LOCK)
    d = io.load(p.panel.src.DEST, PINS[7168])
    bank = io.load(p.panel.DEST, PINS[7171])
    passed = io.load(p.panel.src.file(7173, "verify"), PINS[7173])["passed"]
    return {
        "run": 7181,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7168, 7171, 7173, 7180)],
        "freeze": LOCK,
        "commit": COMMIT,
        "thresholds": p.THRESHOLDS.tolist(),
        "gaps": GAPS,
        "bounds": BOUNDS,
        "layout": "Only the 0.5 gate determines acceptance. Oracle ceilings use the actual targets and cannot serve as policies. The last bound permits a perfect prediction whenever e is nonzero.",
    }, evaluate(bank["choice"], fixed["decision"], fixed["active"], d["index"], passed)


if __name__ == "__main__":
    io.save(DEST, *report())
