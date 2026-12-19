"""R5389. Allocate a single check using known remaining requests at decision time."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_stream_feedback as fb

REG = "d99cd543ffcb2960592d561b2b7e8f0e295a5026"
DEST = fb.gate.f.ROOT / "rtm-autoresearch-5389-stream-horizon.npz"
METHODS = ("horizonSquaredGap", "gap", "horizon", "horizonGap", "random")
METRICS = ("change", "requests", "gap", "last", "utility")


def decide(values, sixth):
    if (
        values.shape[0] != 2
        or values.shape[2:] != sixth.shape
        or not ((values >= 0) & (values <= 1)).all()
        or not np.issubdtype(sixth.dtype, np.integer)
        or not ((sixth >= 0) & (sixth <= 61)).all()
    ):
        raise ValueError("Invalid forecasts or decision time")
    d = abs(values[0] - values[1])
    h = np.broadcast_to(62 - sixth.astype(np.int64), d.shape)
    utility = h * d**2
    w = fb.pairs.allocation(np.stack([utility, d, h, h * d, np.zeros_like(d)]))
    np.testing.assert_array_equal(w[..., ::2] + w[..., 1::2], 1.0)
    np.testing.assert_array_equal(w[-1], 0.5)

    def selected(a):
        x = w * a
        return x[..., ::2] + x[..., 1::2]

    u = selected(utility)
    assert (u[0] >= u - 1e-14).all()
    change = abs(w[..., ::2] - w[1, ..., ::2])
    stats = np.stack(
        [change, selected(h), selected(d), selected(h == 1), u], axis=-1
    ).mean((-3, -2))
    return w, stats


def load_inputs(train, i):
    pred = fb.refit.weights.pred if train else fb.info.request.pred
    source = fb.refit.weights.path(i) if train else fb.info.request.path(i)
    lock = fb.refit.LOCKS[i] if train else fb.info.allocation.FILES[i]
    assert pred.sha(source) == lock
    path = pred.inputs.path(i)
    with np.load(source) as z:
        assert str(z["scores"]) == pred.sha(pred.output(i))
        v = z["probabilities" if train else "probability"]
    with np.load(pred.output(i)) as z:
        assert str(z["input"]) == pred.sha(path)
    with np.load(path) as z:
        sixth = z["steps"][:, 5]
    order, b = fb.stream.paths(((5332 if train else 5336) + i) * 100 + 1)
    h = order + np.arange(8)[:, None, None] * 32
    assert v.shape == (2, 2, 256, 9) and sixth.shape == (256,)
    return v[:, :, h, b], sixth[h], h, b, lock


def record(train, i):
    values, sixth, h, b, lock = load_inputs(train, i)
    w, stats = decide(values, sixth)
    np.testing.assert_array_equal(w, decide(values[::-1], sixth)[0])
    ix = (9 * h + b).ravel()
    weights = np.array(
        [
            [
                np.bincount(ix, row.ravel(), minlength=256 * 9).reshape(256, 9) / 128
                for row in t
            ]
            for t in w.transpose(1, 0, 2, 3, 4)
        ]
    )
    np.testing.assert_array_equal(weights.reshape(2, 5, 8, -1).sum(-1), 16)
    return weights, stats.transpose(1, 0, 2, 3), lock


def report():
    assert fb.gate.f.pred.sha(fb.info.DEST) == fb.PACK
    out = {
        "run": 5389,
        "registration": REG,
        "methods": METHODS,
        "metrics": METRICS,
        "pack": fb.PACK,
    }
    for train, stage in ((True, "train"), (False, "test")):
        weights, stats, files = map(
            np.array, zip(*(record(train, i) for i in range(4)))
        )
        assert stats.shape == (4, 2, 5, 8, 5)
        if not train:
            with np.load(fb.info.DEST) as z:
                np.testing.assert_array_equal(
                    weights[:, :, 1], z["weights"][:, :, 2, 0]
                )
        out[stage + "Weights"] = weights
        out[stage + "Stats"] = stats
        out[stage + "Files"] = files
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = report()
    with args.output.open("xb") as out:
        np.savez_compressed(out, **data)
    print(fb.gate.f.pred.sha(args.output))
