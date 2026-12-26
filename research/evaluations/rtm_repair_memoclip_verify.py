"""R7589. Replay the common RMS cap, signed answer changes and stress metrics."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoaudit_verify import _RATES, _UNIT, _audit
from rtm_repair_memofeedback_verify import _contrast, _vote

_LIMIT = 0.01
_GROUPS = np.arange(32).reshape(4, 8).T


def _cap(norm, scale, shape, axis):
    n = np.asarray(norm, dtype=float)
    factor = np.asarray(scale, dtype=float)
    if (
        n.shape != shape
        or not np.isfinite(n).all()
        or (n < 0).any()
        or not np.isfinite(factor).all()
        or ((factor <= 0) | (factor > 1)).any()
    ):
        raise ValueError("Invalid RMS or scale")
    peak = n.max(axis=axis)
    if factor.shape != peak.shape:
        raise ValueError("Expected one scale shared by all source signs")
    target = np.ones_like(peak)
    np.divide(_LIMIT, peak, out=target, where=peak > _LIMIT)
    # Scale is computed on-device in float32.
    np.testing.assert_allclose(factor, target, atol=2e-7, rtol=0)
    if np.any(n * np.expand_dims(factor, axis) > _LIMIT + 1e-8):
        raise ValueError("The common rescaling exceeds the allowed RMS")


def _paths(r):
    _cap(r["norm"], r["scale"], (7, 3, 2, 1024), 1)
    base = _contrast(r, "off", (1024, 2))
    full = _contrast(r, "logits", (7, 3, 7, 2, 1024, 2))[:, :, 0]
    limited = _contrast(r, "clip", (7, 3, 2, 1024, 2))
    baseline = base[::2] - base[1::2]
    original = full[..., ::2] - full[..., 1::2]
    clipped = limited[..., ::2] - limited[..., 1::2]
    result = _vote(
        np.stack((original - baseline, clipped - baseline, original, clipped), axis=-1)
    )
    # Rebuild each observable pair under both possible hidden worlds.
    rows = [
        j
        for j, (_, _, owner, requested, _) in enumerate(np.ndindex(32, 2, 2, 2, 2))
        if owner == requested
    ]
    out = np.empty((32, 8, 2, 2, 3, 4), dtype=np.int8)
    for a, b in np.ndindex(2, 2):
        state, other = (0, 5) if a == b else (1, 4)
        observed = result[state, :, b]
        np.testing.assert_array_equal(observed, result[other, :, 1 - b])
        if a == b:
            np.testing.assert_array_equal(observed, result[3, :, b])
        out[:, :, a, b] = observed[:, rows, :].transpose(1, 0, 2).reshape(32, 8, 3, 4)
    return out


def decisions(d, raw):
    if len(raw) != 2 or not np.array_equal(d["styles"], np.arange(32) % 16):
        raise ValueError("Unexpected model or style assignment")
    return np.stack([_paths(r) for r in raw])


def _expected(paths):
    # Each operator is tested in seven folds, with the same sign law. Count
    # each once and sum its credit across the two worlds and five regimes.
    points = np.zeros((2, 2, 4), dtype=np.int64)
    for first, last in _RATES:
        signs = _audit(first, last)
        for shifted, (p, q) in enumerate(((first, last), (last, first))):
            for world, a, b in np.ndindex(2, 2, 2):
                mass = (p if a != world else 20 - p) * (q if b != world else 20 - q)
                votes = paths[:, :, :, a, b]
                counts = (1 + (1 - 2 * world) * votes).sum(axis=(1, 2), dtype=np.int64)
                points[:, shifted] += mass * np.einsum("s,msp->mp", signs, counts)
    return points / (_UNIT * 256)


def _stress(r):
    _cap(r["stressNorm"], r["stressScale"], (3, 24), 0)
    native = np.asarray(r["stressNativeError"], float)
    before, after = np.asarray(r["baseIds"]), np.asarray(r["alteredIds"])
    if (
        native.shape != (24,)
        or not np.isfinite(native).all()
        or ((native < 0) | (native > 0.003)).any()
        or before.shape != (24,)
        or after.shape != (3, 3, 24)
        or any(a.dtype.kind not in "iu" or (a < 0).any() for a in (before, after))
    ):
        raise ValueError("Invalid stress capture or neutral replay drift")
    tv, kl = (np.asarray(r[k], float) for k in ("tvBlocks", "klBlocks"))
    if (
        tv.ndim != 4
        or tv.shape[:3] != (3, 3, 24)
        or not tv.shape[-1]
        or kl.shape != tv.shape
        or not np.isfinite(tv).all()
        or not np.isfinite(kl).all()
        or (tv < 0).any()
    ):
        raise ValueError("Invalid vocabulary-block contributions")
    # The signs are equally likely. Individual KL blocks may be negative.
    distance = tv.sum(axis=-1)
    divergence = kl.sum(axis=-1)
    flips = np.count_nonzero(after != before, axis=(1, 2))
    return distance.mean((1, 2)), divergence.mean((1, 2)), flips


def recount(paths, raw):
    expected = _expected(paths)
    tv, kl, flips = [
        np.stack(xs) for xs in zip(*(_stress(r) for r in raw), strict=True)
    ]
    loss = expected[..., [0, 2]] - expected[..., [1, 3]]
    protected = (
        (tv[:, 2] <= 0.01 + 1e-12)
        & (tv[:, 2] <= tv[:, 1] / 2 + 1e-12)
        & (flips[:, 2] <= 1)
        & (loss <= 0.005 + 1e-12).all(axis=(1, 2))
    )
    return {
        "expected": expected,
        "tv": tv,
        "kl": kl,
        "flips": flips,
        "protected": protected,
    }


def verify(d, raw, z, y):
    paths = decisions(d, raw)
    _check({"paths": z["paths"]}, {"paths": paths})
    for key, value in (("rates", np.array(_RATES) / 20), ("groups", _GROUPS)):
        if key in z:
            np.testing.assert_array_equal(z[key], value)
    result = recount(paths, raw)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memoclip_policy as p
    import rtm_repair_memoclip_score as s
    import rtm_repair_memosigned_data as src

    io, pins = p.io, p.PINS
    d = io.load(src.DEST, pins[7581])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7582)]
    z = io.load(p.DEST, pins[7587])
    y = io.load(s.DEST, pins[7588])
    return {
        "run": 7589,
        "registration": p.REG,
        "sources": [pins[i] for i in (7581, 7582, 7583, 7587, 7588)],
        "layout": "Verify one RMS scale per sign triplet. Reconstruct edited and full predictions, integrate audit outcomes, and aggregate 72 stress cases per method.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memoclip_policy as p

    p.io.save(p.file(7589, "verify"), *report())
