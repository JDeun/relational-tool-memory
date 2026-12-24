"""Post-score upper bounds for keeping a correction or ignoring it completely."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_sentinelscore import endpoints

REG = "a0e50d90549fbeb7bf740c415a0d6488a702e2cc"
WIDTH = (1, 2, 4, 8)


def frontier(base, path, width):
    # At exactly k reversions of whole groups, keep the largest attainable hit count.
    row = [0]
    for offset in range(0, 64, width):
        use = slice(offset, offset + width)
        keep, skip = int(path[use].sum()), int(base[use].sum())
        left = [v + keep for v in row] + [-1]
        right = [-1] + [v + skip for v in row]
        row = [max(a, b) for a, b in zip(left, right, strict=True)]
    return row


def bound(base, path, threshold):
    if (
        any(a.shape != (64,) or a.dtype != np.bool_ for a in (base, path))
        or not isinstance(threshold, (int, np.integer))
        or isinstance(threshold, bool)
        or not 0 <= threshold <= 64
    ):
        raise ValueError("Expected 64 binary outcomes and a fixed number of hits")
    upper = []
    minimum = []
    start = int(path.sum())
    for width in WIDTH:
        b = base.reshape(-1, width).sum(1)
        p = path.reshape(-1, width).sum(1)
        best = int(np.maximum(b, p).sum())
        prefix = start + np.r_[0, np.cumsum(np.sort(b - p)[::-1])]
        exact = frontier(base, path, width)
        np.testing.assert_array_equal(prefix, exact)
        if best != max(exact):
            raise ArithmeticError("Invalid reversion frontier")
        upper.append(best)
        minimum.append(
            next((k * width for k, v in enumerate(exact) if v > threshold), None)
        )
    if upper != sorted(upper, reverse=True) or upper[0] != int((base | path).sum()):
        raise ArithmeticError("Invalid grouping or bound")
    return {"upper": upper, "gain": [u - start for u in upper], "minReplies": minimum}


def report(folder, digest):
    names, scores, yes, types = endpoints(folder, digest)
    if len(names) == 9:
        from rtm_repair_memodaydory_focuspanel import design

        candidate, layout, direct = 7, design()[1], (1, 2, 4, 5, 6, 8)
    elif len(names) == 13:
        from rtm_repair_memodaydory_twostate_prepare import design

        candidate, layout, direct = 10, design()[1], (1, 2, 4, 5, 6, 8, 9, 11)
    elif len(names) == 17:
        from rtm_repair_memodaydory_boundwrite_prepare import TEST
        from rtm_repair_memodaydory_boundwrite_run import DIRECT
        from rtm_repair_memodaydory_mistake_prepare import design

        candidate, layout, direct = 12, design(TEST)[1], DIRECT
    elif len(names) == 14:
        from rtm_repair_memodaydory_mistake_prepare import TEST, design

        candidate, layout, direct = 11, design(TEST)[1], (1, 2, 4, 5, 6, 8, 9, 10, 12)
    else:
        raise ValueError("Unsupported source")
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
    ordered = np.argsort(layout.ravel())
    good = (
        ((scores > 0) == yes)
        .reshape(len(names), 32, 2)[:, ordered]
        .reshape(len(names), 64)
    )
    hits = good.sum(1)
    np.testing.assert_array_equal(hits, np.asarray(types).sum(1))
    primary = json.loads((folder / "scores.json").read_text())
    k = primary["bestDirect"]
    if k not in direct or hits[k] != max(hits[list(direct)]):
        raise ValueError("Invalid fixed comparison")
    return {
        "registration": REG,
        "source": digest,
        "retrospective": len(names) in (9, 13),
        "base": int(hits[0]),
        "bestDirect": names[k],
        "width": list(WIDTH),
        "threshold": int(hits[k]),
        "verified": True,
        "paths": {
            names[j]: {"fixed": int(hits[j]), **bound(good[0], good[j], hits[k])}
            for j in (candidate, k)
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            report(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, allow_nan=False
        )
    )
