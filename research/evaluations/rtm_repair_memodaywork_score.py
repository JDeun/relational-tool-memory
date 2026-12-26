"""R8734. Compute ideal reuse distance and replay actual unpadded workloads."""

from collections import Counter, OrderedDict

import numpy as np
import rtm_repair_memodaywork_data as data
from rtm_repair_memodaybytes_check import _access


def threshold(batches, size):
    recent = []
    required = 0
    # In the no-recomputation case a hit is any previously used notice.
    for batch in batches:
        hits = [int(x) for x in batch if x in recent]
        missed = [int(x) for x in batch if x not in recent]
        for x in hits:
            required = max(
                required, sum(size[k] for k in recent[: recent.index(x) + 1])
            )
            recent.remove(x)
            recent.insert(0, x)
        for x in missed:
            required = max(required, int(size[x]))
            recent.insert(0, x)
    return int(required)


def trace(batches, size, limit, lengths, neural):
    cache = OrderedDict()
    used = 0
    log = []
    for batch in batches:
        missing = []
        for x in batch:
            if x in cache:
                cache.move_to_end(x)
            else:
                missing.append(x)
        for x in missing:
            while used + size[x] > limit:
                used -= cache.popitem(last=False)[1]
            cache[x] = size[x]
            used += size[x]
        counts = Counter(lengths[missing].ravel()) if neural else Counter()
        log.append(
            [
                len(missing),
                sum(counts.values()),
                sum(k * v for k, v in counts.items()),
                sum((v + 7) // 8 for v in counts.values()),
            ]
        )
    return np.array(log, dtype=np.int64)


def report():
    public, ep = data.measured.read(8726), data.measured.read(8727)
    batches, _ = _access(public, ep)
    lengths = data.read(8733)["lengths"]
    sizes = np.array([8 + len(s.encode("utf-8")) for s in public["test"]])
    # 8 bytes for the pair of scores in both internal variants.
    payload = np.array([[8204, 1045, 8, 8, 8], [13320, 1684, 8, 8, 8]])
    need = np.empty((2, 5), dtype=np.int64)
    totals = np.empty((2, 5, 2, 128, 4), dtype=np.int64)
    for i in range(2):
        raw = data.measured.read(8728 + i)
        for arm, row in enumerate(payload[i]):
            need[i, arm] = threshold(batches, sizes + row)
            for b, limit in enumerate(data.measured.LIMITS):
                xs = trace(batches, sizes + row, limit, lengths[i], arm != 4)
                np.testing.assert_array_equal(xs[:, 0].cumsum(), raw["misses"][arm, b])
                totals[i, arm, b] = xs
    return {
        "run": 8734,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8726, 8727, 8728, 8729, 8733)],
        "layout": "Misses, backbone sequences, input tokens and full-model forward calls reconstructed from misses and unpadded length groups. Final block replays are separate.",
    }, {
        "tensorBytes": payload,
        "minimum": need,
        "work": totals,
        "sums": totals.sum(3),
        "saving": 1 - need[:, 1] / need[:, 0],
    }


if __name__ == "__main__":
    data.io.save(data.file(8734, "score"), *report())
