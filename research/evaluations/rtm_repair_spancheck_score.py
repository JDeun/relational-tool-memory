"""R7298. Estimate case-usefulness error under each length stratum."""

import numpy as np
import rtm_repair_spancheck_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7298, "score")
LOCK = "1011dc1e068b66b5f30fe2e82724a66a029f7d6861a2aa953c9e845d48053639"
COMMIT = "877a3c94df0e2d34d72f236118f9b06843a0a05c"


def summarize(count, mse):
    if (
        count.shape != (5, 3)
        or mse.shape != (2, 5, 3, 9)
        or not (count >= 0).all()
        or not ((mse >= 0) & (mse <= 1)).all()
    ):
        raise ValueError("Invalid panel counts or errors")
    keep = np.arange(5) != np.arange(-1, 5)[:, None]
    w = keep[:, :, None] * count
    freq = w.sum(1)
    pooled = np.einsum("kpc,mpcv->kmcv", w, mse) / np.maximum(freq[:, None, :, None], 1)
    gap = pooled[:, :, 1, 2] - pooled[:, :, 1, 7]
    passed = (
        (gap[0] >= 0.005 - 1e-12) & (gap[1:].min(0) > 1e-12) & (freq[:, 1] > 0).all()
    )
    return {"count": count, "mse": mse, "pooled": pooled, "gap": gap, "passed": passed}


def grade(key, f):
    if not np.array_equal(f["equal"][0], f["equal"][1]):
        raise ValueError("Length must agree across models")
    sign = (0.5 - key[:, :, None, None]) * np.array([1, -1])[:, None]
    y = 0.5 + p._vote(f["part"]) * sign
    loss = np.square(f["u"] - y[..., None]).mean(3)
    equal = f["equal"][0]
    flags = np.stack([np.ones_like(equal), equal, ~equal], -1)
    count = flags.sum((1, 2))
    error = np.einsum("ptvc,mptvj->mpcj", flags, loss) / np.maximum(1, count[..., None])
    return summarize(count, error)


def inputs():
    if PINS[7297] != LOCK:
        raise ValueError("Changed estimates")
    return np.stack([d["index"][:, 2] for d in p.prior.load_data()]), io.load(
        p.DEST, LOCK
    )


def report():
    return {
        "run": 7298,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES[::3], 7297)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Strata all, equal, unequal. Counts are ticket by past input. Zero count has no estimate. Pooled first all, then omit one test from aggregate; gains positive for equal-only training.",
    }, grade(*inputs())


if __name__ == "__main__":
    io.save(DEST, *report())
