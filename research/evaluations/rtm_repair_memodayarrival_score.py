"""R8776. Enqueue serial requests immediately or wait for the fourth."""

import numpy as np
import rtm_repair_memodayarrival_data as data


def latency(steps, batch, gap):
    # Independent queues for each policy. Occupancy is relative to each arrival.
    wait = np.zeros_like(batch)
    seq = []
    for j in range(4):
        delay = wait + steps[..., j]
        seq.append(delay)
        wait = np.maximum(0, delay - gap)
    grouped = np.stack([batch + (3 - j) * gap for j in range(4)], axis=-1)
    return np.stack([np.stack(seq, axis=-1), grouped], axis=1)


def threshold(steps, batch):
    lo = np.zeros(batch.shape[:2])
    hi = steps.sum(-1).max(2)
    for _ in range(56):
        mid = (lo + hi) / 2
        total = latency(steps, batch, mid[:, :, None]).mean((-2, -1))
        fast = total[:, 1] < total[:, 0]
        lo = np.where(fast, mid, lo)
        hi = np.where(fast, hi, mid)
    return lo


def report():
    panel = data.read(8775)
    steps, batch = panel["steps"], panel["batch"]
    gaps = panel["gaps"]
    lags = np.stack([latency(steps, batch, d) for d in gaps])
    cuts = threshold(steps, batch)
    avg = lags.mean((-2, -1))
    p50, p95 = np.quantile(lags, [0.5, 0.95], axis=(-2, -1))
    first = lags[..., 0].mean(-1)
    final = lags[..., 3].mean(-1) + 3 * gaps[:, None, None, None]
    k = int(np.flatnonzero(gaps == 40)[0])

    def wins(x):
        return x[:, 1, 4] < x[:, 0, 4]

    expected = (
        wins(avg[0])
        & wins(p95[0])
        & ~wins(avg[k])
        & (first[0, :, 1, 4] > first[0, :, 0, 4])
    )
    return {
        "run": 8776,
        "registration": data.REG,
        "sources": [data.PINS[8775]],
        "layout": "Simulated gap x model x mode x method. Time from each request's own arrival in ms. Final is from first arrival. Cuts are per model and method.",
    }, {
        "lags": lags,
        "mean": avg,
        "p50": p50,
        "p95": p95,
        "first": first,
        "final": final,
        "cuts": cuts,
        "expected": expected,
        "directSerial": (avg[1:, :, 0, 0] < avg[1:, :, 1, 0]).all(0),
    }


if __name__ == "__main__":
    data.io.save(data.file(8776, "score"), *report())
