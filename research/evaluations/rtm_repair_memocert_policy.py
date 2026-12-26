"""R7527. Estimate reader reliability only on R7506 function requests."""

import numpy as np
import rtm_repair_memobranch_data as previous
import rtm_repair_memofrozen_data as src
from rtm_repair_memobind_policy import choose

io, PINS = src.io, src.PINS
REG = "1ccb44b52903759def45d87b4ba2b693a1f38a7b"
INDEX = [0, 4, 5, 10, 12]
SHARED = [0, 1, 2, 0, 0]


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocert-{label}.json"


DEST = file(7527, "policy")


def readings(x):
    m = x["margin"]
    if (
        m.shape != (2, 32, 2, 2, 2, 2, 2, 16)
        or not np.isfinite(m).all()
        or not np.array_equal(x["paths"], choose(m))
    ):
        raise ValueError("Unmatched reader scores")
    return m[..., INDEX], x["paths"][..., INDEX]


def fit(old):
    m, y = readings(old)
    a, b = [
        v.reshape(2, 32, 2, 4, 2, 2, 5)[:, :, :, [0, 3], :, :, :3].reshape(2, 512, 3)
        for v in (m, y)
    ]
    target = np.tile([1, -1], 256)[:, None]
    cut = np.median(abs(a), axis=1)
    high = abs(a) > cut[:, None]
    weights = np.stack([~high, high], -1).astype(float) / 16
    n = weights.sum(1)
    earned = ((1 + b * target) / 2)[..., None]
    rates = (6 + (weights * earned).sum(1)) / (8 + n)
    return cut, rates, n


def policy(old, x):
    cut, rates, n = fit(old)
    m, read = readings(x)
    r = x["prob"]
    if (
        r.shape != (2, 32, 2, 2, 2)
        or not np.isfinite(r).all()
        or not ((0 <= r) & (r <= 1)).all()
        or not np.array_equal(x["use"], r * 0.75 > 0.5)
    ):
        raise ValueError("Changed source calibration")
    high = abs(m) > cut[:, SHARED].reshape(2, 1, 1, 1, 1, 1, 1, 5)
    lowq, highq = [
        rates[:, SHARED, j].reshape(2, 1, 1, 1, 1, 1, 1, 5) for j in range(2)
    ]
    q = np.where(high, highq, lowq)
    use = r[..., None, None, None] * q > 0.5
    follow = x["follow"]
    if (use & ~follow[..., None, None, None]).any():
        raise ValueError("Selected outside source")
    copy = x["copy"][None, :, None, None, None, :, None, None]
    votes = np.where(use, read, copy)
    return {
        "cut": cut,
        "rates": rates,
        "weights": n,
        "q": q,
        "read": read,
        "votes": votes,
        "use": use,
        "follow": follow,
        "fixed": x["votes"][..., INDEX],
    }


def report():
    old = io.load(previous.file(7506, "policy"), PINS[7506])
    x = io.load(src.file(7524, "policy"), PINS[7524])
    return {
        "run": 7527,
        "registration": REG,
        "sources": [PINS[n] for n in (7506, 7524)],
        "layout": "Five readers in order internal, trained direct, position cosine, internal with wrong past, internal restored. The last two share the clean internal table. Fit on R7506 only.",
    }, policy(old, x)


if __name__ == "__main__":
    io.save(DEST, *report())
