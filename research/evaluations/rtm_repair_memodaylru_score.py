"""R8639. Execute request-by-request LRU replacements without future knowledge."""

from collections import OrderedDict

import numpy as np
import rtm_repair_memodaylru_data as data


def misses(seq, capacity):
    if not isinstance(capacity, int) or capacity < 0:
        raise ValueError("Need a nonnegative integral cache capacity")
    if not capacity:
        return len(seq)
    live = OrderedDict()
    cold = 0
    for k in seq:
        if k in live:
            live.move_to_end(k)
        else:
            cold += 1
            if len(live) == capacity:
                live.popitem(last=False)
            live[k] = None
    return cold


def expected(n, r, capacity):
    return n * r - (r - 1) * np.minimum(capacity, n)


def report():
    public = data.prior.read(8633)
    seq = data.orders()
    pairs = list(zip(public["marked"].tolist(), public["other"].tolist(), strict=True))
    inverse = seq[0].argsort()
    ordered = [pairs[i] for i in inverse]
    swapped = [frozenset(key) for key in ordered]
    if len(set(ordered)) != 128 or len(set(swapped)) != 64:
        raise ValueError("Unexpected key counts")
    counts = np.empty((len(seq), 3, len(data.CAPS)), dtype=np.int64)
    full = np.zeros(len(seq), dtype=np.int64)
    for j, row in enumerate(seq.tolist()):
        a = [swapped[idx] for idx in row]
        b = [ordered[idx] for idx in row]
        counts[j, 0] = [misses(a, c) for c in data.CAPS]
        counts[j, 1] = [misses(b, c * 2) for c in data.CAPS]
        counts[j, 2] = [misses(b, c) for c in data.CAPS]
        full[j] = misses(a, 64)
    cap = np.array(data.CAPS)
    theory = np.stack(
        [expected(64, 4, cap), expected(128, 2, 2 * cap), expected(128, 2, cap)]
    )
    mean = counts[2:].mean(axis=0)
    bounds = np.quantile(counts[2:], [0.025, 0.975], axis=0)
    i = data.CAPS.index(16)
    ratio = 1 - mean[0, i] / mean[1, i]
    return {
        "run": 8639,
        "registration": data.REG,
        "sources": [data.PINS[8633]],
        "seed": data.SEED,
        "caps": data.CAPS,
        "layout": "Sequences: registered, interleaved, 4096 permutations. Keys: mirrored with C, ordered with 2C, ordered with C. Direct retains 64 scores. No time extrapolation.",
    }, {
        "count": counts,
        "full": full,
        "expected": theory,
        "mean": mean,
        "bounds": bounds,
        "saved": np.asarray(ratio),
        "passes": np.asarray(ratio >= 0.1),
    }


if __name__ == "__main__":
    data.io.save(data.file(8639, "score"), *report())
