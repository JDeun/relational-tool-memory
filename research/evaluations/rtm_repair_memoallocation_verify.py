"""R7748. Replay paired verification from each display's votes and confidence."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_READERS = (0, 11, 12, 18)
_ROWS = np.array(list(np.ndindex(64, 2, 2, 2, 2)))
_WORLDS = np.array(list(np.ndindex(2, 2)))


def _layout(d, r):
    if "rows" in d:
        np.testing.assert_array_equal(d["rows"], _ROWS)
    if "worlds" in d:
        np.testing.assert_array_equal(d["worlds"], _WORLDS)
    vote, margin = np.asarray(r["vote"]), np.asarray(r["margins"])
    if (
        vote.shape != (2, 4, 1024, 36)
        or vote.dtype.kind != "i"
        or vote.min() < -1
        or vote.max() > 1
    ):
        raise ValueError("Malformed R7740 votes")
    if (
        margin.shape != vote.shape
        or margin.dtype.kind != "f"
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Malformed R7740 margins")

    def arrange(x):
        # group, task, observed world, layout, model, reader
        return (
            np.take(x, _READERS, axis=-1)
            .reshape(2, 4, 16, 4, 16, 4)
            .transpose(2, 3, 1, 4, 0, 5)
        )

    return arrange(vote), arrange(np.abs(margin))


def _pairs(x):
    # Share layout, model and reader, crossing both past worlds independently.
    i, j = np.triu_indices(4, 1)
    return x[:, i, :, None], x[:, j, None, :]


def reconstruct(d, r):
    vote, confidence = _layout(d, r)
    first, last = _pairs(confidence)
    # Direct comparisons also cover adjacent floating values and exact ties.
    order = (first > last).astype(np.int8) - (first < last).astype(np.int8)
    _, _, left, right, rev = _ROWS[:16].T
    orientation = 1 - 2 * (left ^ right ^ rev)
    parity = 1 - 2 * (_WORLDS[:, 0] ^ _WORLDS[:, 1])
    signs = np.outer(parity, orientation)[..., None, None]
    # In eighths of a point, mixing a 3:1 law with half credit for ties.
    # A wrong left record inverts the target. Checking affects only that
    # branch and reads the vote in the corrected world.
    signed = signs * vote
    base = 3 * (1 + signed) + (1 - signed)
    gain = signed[:, :, np.arange(4) ^ 2] + signed
    a, b = _pairs(base)
    da, db = _pairs(gain)
    # Use 32nds per pair after averaging the tasks and splitting ties.
    neither = 2 * (a + b)
    uniform = neither + da + db
    shift = order * (da - db)
    counts = np.stack(
        (neither, uniform, uniform + shift, uniform - shift, neither + 2 * (da + db)),
        axis=-1,
    )
    total = counts.sum((1, 2, 3, 4)).transpose(1, 0, 2, 3)
    denom = 32 * 6 * 4 * 4 * 16
    return order.reshape(-1, 2, 4), {
        "groups": total / denom,
        "overall": total.sum(1) / (16 * denom),
    }


def verify(d, r, z, y):
    order, metrics = reconstruct(d, r)
    _check({"order": z["order"]}, {"order": order})
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memoallocation_policy as p
    import rtm_repair_memocontext_data as src
    import rtm_repair_memocontext_policy as prev

    sources = (7737, 7740, 7746, 7747)
    paths = (src.DEST, prev.DEST, p.file(7746, "policy"), p.file(7747, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7748,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Rebuild all within-family orders by direct absolute comparison. Count paired expected credit in units of 1/32, then aggregate by family and reader.",
    }
    if save:
        p.io.save(p.file(7748, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
