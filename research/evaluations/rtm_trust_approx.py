"""R1285. Transfer approximations fit only to R1041 reads onto R1044 evidence."""

import numpy as np
import rtm_trust_defer as parent
import torch

b, carry, seal, old = parent.b, parent.carry, parent.seal, parent.old
mix = carry.study
digest = carry.digest
PATH = carry.root / "rtm-autoresearch-1285-approx.json.gz"
MODES = {"bilinear": 56, "linear": 7, "quadratic": 84}
KEYS = ("B", "block_learn", "random_learn")


def features(x, mode):
    a, current = np.moveaxis(
        2 * np.asarray(x, dtype=np.float64).reshape(-1, 2, 8), 1, 0
    )
    assert mode in MODES and np.isfinite(a).all() and np.isfinite(current).all()
    for v in (a, current):
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-10, rtol=0)
    d = current - a
    if mode == "linear":
        return d
    left = a if mode == "bilinear" else np.column_stack([a, d])
    return (left[:, :, None] * d[:, None, :]).reshape(len(a), -1)


def fit():
    source = b.fresh.read(seal.fixed.direct.data.PATH)
    assert digest(source) == seal.transfer.TRAINING
    rows = source["held"]["x"]
    targets = []
    for m in seal.MODELS:
        outputs, proof = seal.fixed.verify(m, b.fresh.read(seal.raw(1041, m)))
        assert proof["valid"]
        targets.append(outputs["residual"])
    y = np.column_stack(targets)
    assert y.shape == (12288, 3)
    fits = {}
    for mode, limit in MODES.items():
        x = features(rows, mode)
        coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-10)
        assert np.isfinite(coef).all() and 0 < rank <= limit
        fits[mode] = {"rank": int(rank), "coef": coef.tolist()}
    return fits


def predict(rows, fits):
    out = {}
    for mode, info in fits.items():
        signal = features(rows, mode) @ np.asarray(info["coef"])
        assert np.isfinite(signal).all() and not signal[::64].any()
        out[mode] = signal.clip(-1, 1)
    return out


def moments(x, z, signal, stats):
    base = seal.panel.forecast(x, signal)
    d = mix.forecast(z, signal)
    return {
        "B": np.stack([base, base**2], axis=-1),
        **{k: old.predictions(stats[k], base, d) for k in KEYS[1:]},
    }


def bounds(actual, approx):
    # One binary outcome applies to every virtual permutation of a query.
    dm, ds = np.moveaxis(approx - actual, -1, 0)
    return np.maximum(ds, ds - 2 * dm)


def inputs():
    items, _, key = seal.load()
    assert key == mix.bounds.LOCK
    x = np.asarray([e["x"] for e in items])
    stats = b.fresh.read(parent.previous.PATH)
    assert digest(stats) == parent.LOCK
    return items, x, stats["rows"]


def prepare():
    fits = fit()
    items, x, stats = inputs()
    estimates = predict(x, fits)
    states, q, _ = mix.extract(items, x)
    original = b.fresh.read(mix.PATH)
    assert digest(original) == carry.SOURCE
    np.testing.assert_array_equal(q, original["probD"])
    flags = np.array([e["matched"] for e in items], bool)
    assert flags.shape == (8, 32) and (flags.sum(1) == 16).all()
    outputs = {}
    for i, m in enumerate(seal.MODELS):
        raw, proof = seal.verify(m, b.fresh.read(seal.raw(1044, m)), seal.raw(1041, m))
        assert proof["valid"]
        truth = raw["residual"]
        actual = moments(x, states["D"], truth, stats)
        for k in KEYS[1:]:
            assert digest(actual[k].tolist()) == stats[k]["hashes"][m]
        rows = {}
        for mode, signals in estimates.items():
            s = signals[:, i]
            pred = moments(x, states["D"], s, stats)
            explained = 1 - np.sum((truth - s) ** 2) / np.sum(truth**2)
            ceiling = {}
            for k, p in pred.items():
                limit = bounds(actual[k], p)
                ceiling[k] = [
                    float(limit[sl][flags[sl]].mean())
                    for sl in (slice(4), slice(4, None))
                ]
            rows[mode] = {
                "explained": float(explained),
                "upper": ceiling,
                "signal": s.tolist(),
                "hashes": {k: digest(p.tolist()) for k, p in pred.items()},
            }
        outputs[m] = rows
    return {
        "run": 1285,
        "source": mix.bounds.LOCK,
        "orders": parent.LOCK,
        "train": seal.transfer.TRAINING,
        "fits": fits,
        "outputs": outputs,
        "D": states["D"].tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc))
    print({k: v["rank"] for k, v in doc["fits"].items()})
    for model, a in doc["outputs"].items():
        for k, row in a.items():
            print(model, k, row["explained"], row["upper"])
