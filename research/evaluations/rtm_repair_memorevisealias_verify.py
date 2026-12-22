"""R7881. Recount answer conflicts by sorting exact numeric feature rows."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memowhichside_verify import _votes


def _policy(d, z):
    train = _values(d["trainKey"], (1024, 3, 19)).reshape(1024, 57)
    key = _values(d["testKey"], (64, 2, 2, 2, 2, 3, 19))
    clean = np.moveaxis(np.diagonal(key, axis1=2, axis2=3), -1, 2).reshape(512, 57)
    # Numeric sorting treats -0 as +0. Renumber the lexicographic groups
    # by first appearance, with all test-only indices before train-only ones.
    _, first, idx = np.unique(
        np.vstack((clean, train)), axis=0, return_index=True, return_inverse=True
    )
    idx = idx.ravel()
    index = first.argsort().argsort()[idx[:512]]
    overlap = np.isin(idx[:512], idx[512:])
    v = _votes(z["vote"], (2, 64, 2, 2, 2, 15))
    both = np.moveaxis(np.diagonal(v, axis1=3, axis2=4), -1, 3)
    vote = (both[..., None, :] * np.array([[1], [-1]])).reshape(2, 512, 15)
    return {"index": index, "overlap": overlap, "vote": vote}


def _scores(index, overlap, vote):
    row = np.arange(512)
    target = (row // 2 % 2) ^ (row % 2)
    counts = np.bincount(2 * index + target, minlength=2 * (index.max() + 1)).reshape(
        -1, 2
    )
    conflict = counts.min(1)[index] > 0
    masks = np.stack((np.ones(512, bool), overlap, ~overlap, conflict, ~conflict))
    # Every mask contains either all or none of the rows of each group.
    order = index.argsort(kind="stable")
    start = np.r_[0, np.cumsum(counts.sum(1))[:-1]]
    first = order[start]
    ceiling = masks[:, first] @ counts.max(1)
    ordered = vote[:, order, :]
    split = np.maximum.reduceat(ordered, start, axis=1) != np.minimum.reduceat(
        ordered, start, axis=1
    )
    credit = 1 + vote * (1 - 2 * target[:, None])
    points = (masks.astype(np.int64) @ credit) / 2
    return {
        "counts": counts,
        "masks": masks,
        "totals": masks.sum(1),
        "points": points,
        "ceiling": ceiling,
        "split": split,
    }


def verify(d, z, x, y):
    policy = _policy(d, z)
    _check({k: x[k] for k in policy}, policy)
    result = _scores(**policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memorevisealias_policy as p

    sources = (7858, 7861, 7879, 7880)
    paths = (p.src.DEST, p.src.file(7861, "policy"), p.DEST, p.file(7880, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7881,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Sort clean numeric feature vectors, restore first-seen group order, and compare display-adjusted choices. Recount majority ceilings, answer conflicts, train overlap and within-group vote variation.",
    }
    if save:
        p.io.save(p.file(7881, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
