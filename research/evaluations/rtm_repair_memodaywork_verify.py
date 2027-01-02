"""R8735. Exercise the real LRU at the threshold and one byte below it."""

import numpy as np
import rtm_repair_memodaywork_data as data
from rtm_repair_memodaybytes_cache import Cache
from rtm_repair_memodaybytes_check import _access
from rtm_repair_memodaysubject_swap import partners
from rtm_repair_memodaywork_boundary import check_boundary


def independent(batches, lines, n, limit, lengths, is_cpu):
    cache = Cache(limit)
    index = {text: k for k, text in enumerate(lines)}
    result = []

    def compile_rows(texts):
        missed.extend(index[t] for t in texts)
        return {"row": np.zeros((len(texts), n), dtype=np.uint8)}

    for batch in batches:
        missed = []
        if len(batch):
            cache.read(batch, [lines[j] for j in batch], compile_rows)
        groups = []
        if not is_cpu:
            for size in lengths[missed].ravel():
                for bucket in groups:
                    if bucket[0] == size and len(bucket) < 8:
                        bucket.append(size)
                        break
                else:
                    groups.append([size])
        result.append(
            [len(missed), sum(map(len, groups)), sum(map(sum, groups)), len(groups)]
        )
    return np.asarray(result, dtype=np.int64)


def report():
    public, ep = data.measured.read(8726), data.measured.read(8727)
    batches, _ = _access(public, ep)
    lines = public["test"]
    lengths = data.read(8733)["lengths"]
    score = data.read(8734)
    assert lengths.shape == (2, 256, 2) and (lengths > 0).all()
    eq = np.testing.assert_array_equal
    eq(lengths[:, :, 0], lengths[:, partners(lines), 1])
    checks = np.empty((2, 5, 2), dtype=np.int64)
    for i, widths in enumerate(((1024, 1024, 1), (1536, 1536, 256))):
        stored = (
            8 + sum(widths) * 4,
            8 + sum(4 + (w + 1) // 2 for w in widths),
            8,
            8,
            8,
        )
        eq(score["tensorBytes"][i], stored)
        for j, n in enumerate(stored):
            size = int(score["minimum"][i, j])
            checks[i, j] = check_boundary(batches, lines, n, size)
            for b, limit in enumerate(data.measured.LIMITS):
                x = independent(batches, lines, n, limit, lengths[i], j == 4)
                eq(x, score["work"][i, j, b])
                eq(x.sum(0), score["sums"][i, j, b])
    threshold = score["minimum"]
    eq(score["saving"], 1 - threshold[:, 1] / threshold[:, 0])
    return {
        "run": 8735,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8726, 8727, 8733, 8734)],
        "layout": "Real LRU with synthetic payloads of identical width. Counts at threshold and threshold minus one. Unpadded forward groups separately recounted.",
    }, {
        "boundary": checks,
        "saving": threshold[:, 1] * 10 <= 3 * threshold[:, 0],
        "workload": score["sums"][:, 1, 0, 2] == score["sums"][:, 1, 1, 2],
        "pointsSmaller": threshold[:, 2] < threshold[:, 1],
    }


if __name__ == "__main__":
    data.io.save(data.file(8735, "verify"), *report())
