"""R8841. Did live agreement reduce the cost of trusting a recovered tool again?"""

import numpy as np
import rtm_repair_memodaystopflip_data as data


def compare(hits, length, seed=883901):
    diff = (hits[:, 3, None] - hits[:, :3]) / length
    n = diff.shape[-1]
    if n == 0:
        raise ValueError("No transition to low error")
    sample = np.random.default_rng(seed).integers(n, size=(4096, n))
    intervals = np.quantile(diff[:, :, sample].mean(-1), [0.025, 0.975], axis=2)
    return diff.mean(-1), np.moveaxis(intervals, 0, -1)


def gates(delta, ci):
    overall, early = delta[0]
    return np.asarray(
        overall[0] >= 0.01
        and ci[0, 0, 0, 0] > 0
        and early[0] >= -0.02
        and early[1] >= 0.05
        and ci[0, 1, 2, 0] > 0
        and delta[1, 0, 0] >= -0.005
    )


def score(policy, hidden, seed=883901):
    correct = policy["choice"] == hidden["source"]
    regimes = hidden["regime"]
    blocks = regimes[:, ::32]
    if (
        not (np.sort(blocks) == np.arange(4)).all()
        or not (np.repeat(blocks, 32, axis=1) == regimes).all()
    ):
        raise ValueError("Unexpected stream")
    matched, start = np.where((blocks[:, :-1] == 3) & (blocks[:, 1:] < 2))
    early = np.stack(
        [
            correct[:, :, p, 32 * (i + 1) : 32 * (i + 1) + 8].sum((2, 3))
            for p, i in zip(matched, start, strict=True)
        ],
        -1,
    )
    late = np.stack(
        [
            correct[:, :, p, 32 * (i + 2) - 8 : 32 * (i + 2)].sum((2, 3))
            for p, i in zip(matched, start, strict=True)
        ],
        -1,
    )
    total = correct.sum((3, 4))
    base, bc = compare(total, 1024, seed)
    short, sc = compare(early, 64, seed)
    delta = np.stack([base, short], axis=1)
    ci = np.stack([bc, sc], axis=1)
    by = np.stack(
        [
            (correct * (regimes == k)[None, None, :, :, None]).sum((2, 3, 4))
            for k in range(4)
        ],
        axis=-1,
    )
    return {
        "hits": total,
        "byRegime": by,
        "n": np.asarray(len(start) * 64),
        "early": early.sum(2),
        "late": late.sum(2),
        "delta": delta,
        "ci": ci,
        "passed": gates(delta, ci),
    }


def report():
    return {
        "run": 8841,
        "registration": data.REG,
        "sources": [data.PINS[8839], data.PINS[8840]],
        "layout": "Severe/moderate, ignore/signed/anchor only/signal, stream. Regime hits per 16384. Recovery early/late per n observations. Rate differences by condition, overall/early, signal minus other arms. Intervals from 4096 paired draws.",
    }, score(data.read(8839), data.read(8840))


if __name__ == "__main__":
    data.io.save(data.file(8841, "score"), *report())
