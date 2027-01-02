"""R8793. Score recovery from unreliable probes and full-stream adoption costs."""

import numpy as np
import rtm_repair_memodayspare_data as data


def estimate(hits, policies, *, seed=879097):
    """Bootstrap paired 48-stream draws, pooling only eligible policy counts."""
    gains = hits[:, 5, None] - hits[:, [1, 3]]
    draws = np.random.default_rng(seed).integers(48, size=(4096, 48))
    denominators = policies[draws].sum(1)
    if (denominators <= 0).any():
        raise ValueError("No eligible recovery policies in a paired resample")
    differences = gains[draws].sum(1) / denominators[:, None]
    interval = np.quantile(differences, [0.025, 0.975], axis=0).T
    return gains.sum(0) / policies.sum(), interval


def summarize(public, logs, truth, *, seed=879097):
    """Use hidden regimes only for retrospective event alignment."""
    shape = (96, 128, 8)
    if truth["source"].shape != shape or truth["regime"].shape != shape[:2]:
        raise ValueError("Unexpected source or regime layout")
    if any(logs[k].shape != (7, *shape) for k in ("choice", "calls", "use")):
        raise ValueError("Unexpected arm, stream, batch or policy count")

    regime = truth["regime"]
    blocks = regime[:, ::32]
    if (
        not np.array_equal(regime, blocks.repeat(32, axis=1))
        or (np.sort(blocks) != np.arange(4)).any()
    ):
        raise ValueError("Expected four distinct 32-batch regimes in each stream")
    counts = np.stack(
        (logs["choice"] == truth["source"], logs["calls"], logs["use"])
    ).sum(axis=-1, dtype=np.int64)
    # Stream, batch, count type, arm. Every call counts, including unused probes.
    counts = counts.transpose(2, 3, 0, 1)
    totals = counts.reshape(2, 48, 128, 3, 7).sum((1, 2))
    episodes = np.zeros((2, 2), dtype=np.int64)
    phases = np.zeros((2, 2, 4, 3, 7), dtype=np.int64)
    hits = np.zeros((48, 7), dtype=np.int64)
    policies = np.zeros(48, dtype=np.int64)
    for stream, order in enumerate(blocks):
        panel = stream // 48
        for k in range(1, 4):
            before, after = order[k - 1], order[k]
            if before <= 1 and after == 3:
                direction = 0
            elif before == 3 and after <= 1:
                direction = 1
            else:
                continue
            episodes[panel, direction] += 1
            segment = counts[stream, 32 * k : 32 * (k + 1)]
            phases[panel, direction] += np.add.reduceat(segment, [0, 4, 8, 16])
            if panel == 0 and direction == 1:
                hits[stream] += segment[:8, 0].sum(0)
                policies[stream] += 8 * 8

    delta, interval = estimate(hits, policies, seed=seed)
    original, recovery = totals[:, :, 1:3], totals[:, :, 5:7]
    adopt = (recovery[:, 0] > original[:, 0]) & (recovery[:, 1] <= original[:, 1])
    return {
        "totals": totals,
        "episodes": episodes,
        "phases": phases,
        "delta": delta,
        "interval": interval,
        "signalPass": np.asarray((interval[:, 0] > 0).all()),
        "adopt": adopt,
    }


def report():
    return {
        "run": 8793,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in range(8790, 8793)],
        "arms": data.ARMS,
        "layout": "Panel (75%, 40%), direction (low to high, high to low), phase (1-4, 5-8, 9-16, 17-32), count (hits, calls, uses), arm. First-panel resume16 gains over explore16 and watch16, pooled over the first eight recovery batches. Adoption by panel and window (16, 4).",
    }, summarize(*map(data.read, range(8790, 8793)))


if __name__ == "__main__":
    data.io.save(data.file(8793, "score"), *report())
