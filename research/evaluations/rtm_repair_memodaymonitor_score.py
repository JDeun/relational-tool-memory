"""R8788. Count both directions of a transition, preserving stream dependence."""

import numpy as np
import rtm_repair_memodaymonitor_data as data


def estimate(hits, policies):
    """Pool eligible policies within each paired draw of entire streams."""
    gain = hits[:, 5, None] - hits[:, [3, 4]]
    idx = np.random.default_rng(878597).integers(48, size=(4096, 48))
    denominators = policies[idx].sum(1)
    if np.any(denominators <= 0):
        raise ValueError("No qualifying transition in a paired resample")
    draw = gain[idx].sum(1) / denominators[:, None]
    return gain.sum(0) / policies.sum(), np.quantile(draw, [0.025, 0.975], axis=0).T


def summarize(public, logs, truth):
    """Regimes identify scoring windows only after the decisions are frozen."""
    shape = (96, 128, 8)
    if any(logs[k].shape != (7, *shape) for k in ("choice", "calls", "use")):
        raise ValueError("Unexpected arm, stream, batch or policy count")
    if truth["source"].shape != shape or truth["regime"].shape != shape[:2]:
        raise ValueError("Unexpected source or regime layout")
    regime = truth["regime"].reshape(2, 48, 4, 32)
    blocks = regime[..., 0]
    if (regime != blocks[..., None]).any() or (np.sort(blocks) != np.arange(4)).any():
        raise ValueError("Expected four distinct regimes of 32 batches per stream")
    prev, now = blocks[..., :-1], blocks[..., 1:]
    transitions = np.stack(
        ((prev <= 1) & (now == 3), (prev == 3) & (now <= 1)), axis=-1
    )

    # Panel, stream, block, batch, count type, arm. Include every monitor call.
    counts = np.stack(
        (logs["choice"] == truth["source"], logs["calls"], logs["use"])
    ).sum(-1, dtype=np.int64)
    batches = counts.transpose(2, 3, 0, 1).reshape(2, 48, 4, 32, 3, 7)
    totals = batches.sum((1, 2, 3))
    stages = np.add.reduceat(batches[:, :, 1:], [0, 4, 8, 16], axis=3)
    phases = np.einsum("psbd,psbtca->pdtca", transitions, stages)

    # First panel only. Do not give equal weight to streams with one and two
    # transitions, or count non-qualifying streams in the policy denominator.
    eligible = transitions[0].any(-1)
    first_eight = stages[0, :, :, :2, 0].sum(2)
    hits = (first_eight * eligible[..., None]).sum(1)
    delta, interval = estimate(hits, eligible.sum(1) * 8 * 8)
    selective = (totals[:, 0, 6, None] > totals[:, 0, 1:3]) & (
        totals[:, 1, 6, None] <= totals[:, 1, 1:3]
    )
    return {
        "totals": totals,
        "episodes": transitions.sum((1, 2)),
        "phases": phases,
        "delta": delta,
        "interval": interval,
        "signalPass": np.asarray((interval[:, 0] > 0).all()),
        "selectivePass": selective.all(1),
    }


def report():
    return {
        "run": 8788,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in range(8785, 8788)],
        "arms": data.ARMS,
        "layout": "Panel (75%, 40%), direction (low to high, high to low), phase (1-4, 5-8, 9-16, 17-32), count (hits, calls, uses), arm. First-panel paired signal gains over watch16 and watch4 in the first eight batches, pooled per eligible policy.",
    }, summarize(*map(data.read, range(8785, 8788)))


if __name__ == "__main__":
    data.io.save(data.file(8788, "score"), *report())
