"""R7556. Check centered feedback against unedited logits and paired controls."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoabstain_verify import _sigmoid
from rtm_repair_memobranch_verify import _headers, _vote
from rtm_repair_memofeedback_verify import _contrast, _cosine, _credit
from rtm_repair_memofrozen_verify import _tail

_LAYOUT = (32, 2, 2, 2, 2, 2)


def decisions(d, raw):
    slope = np.asarray(d["slope"], dtype=float)
    if (
        len(raw) != 2
        or slope.shape != (2, 2)
        or not np.isfinite(slope).all()
        or np.any((slope < 0) | (slope > 16))
        or not np.array_equal(d["styles"], np.arange(32) % 16)
    ):
        raise ValueError("Unexpected style assignment or calibration")
    owner = _headers(d)
    cos = _cosine(d["testPhi"])
    prob = np.empty((2, 32, 2, 2, 2))
    follow = np.empty_like(prob, dtype=bool)
    paths = np.empty((2, *_LAYOUT, 7, 10), dtype=np.int8)
    for m, r in enumerate(raw):
        name = _contrast(r, "name", (32, 2, 2, 2, 2))
        query = name[..., 0] - name[..., 1]
        first = np.where(owner[..., None], -query[:, :, None, :], query[:, :, None, :])
        prob[m] = _sigmoid(first * slope[m, None, :, None, None])
        follow[m] = (query[:, :, None, :] < -1e-12) == owner[..., None]
        base = _contrast(r, "off", (1024, 2))
        off = base[::2] - base[1::2]
        ab = _contrast(r, "logits", (7, 7, 2, 1024, 2))
        gap = ab[..., ::2] - ab[..., 1::2]
        for row, idx in enumerate(np.ndindex(_LAYOUT[:-1])):
            dst = paths[m][idx]
            paired = gap[..., row].transpose(2, 0, 1)
            dst[..., :7] = _vote(paired - off[row])
            dst[..., 3] = _vote(paired[..., 3])
            dst[..., 7] = cos[idx[0]]
            dst[..., 8] = _vote(off[row])
            dst[..., 9] = _vote(paired[..., 0])
    use = prob * 0.75 > 0.5
    copy = np.array([1, -1], dtype=np.int8)[:, None, None, None]
    votes = np.where(use[..., None, None, None, None], paths, copy)
    return {"use": use, "follow": follow, "prob": prob, "paths": paths, "votes": votes}


def _paired(contrast):
    # Flip both languages and both items of each style together.
    style = (contrast[:, :16] + contrast[:, 16:]).sum(2)
    p = np.empty((2, 8))
    for m, j in np.ndindex(p.shape):
        p[m, j] = _tail(style[m, :, j])
    order = np.argsort(p.ravel())
    adj = np.empty(p.size)
    adj[order] = np.minimum(
        1, np.maximum.accumulate(p.ravel()[order] * np.arange(p.size, 0, -1))
    )
    adjusted = adj.reshape(p.shape)
    lang = contrast.sum(1)
    passed = (adjusted <= 0.05) & (lang > 0).all(1) & (100 * lang.sum(1) >= 2 * 1024)
    return adjusted, passed


def recount(z):
    paths, votes = z["paths"], z["votes"]
    for v in (paths, votes):
        if (
            v.shape != (2, *_LAYOUT, 7, 10)
            or v.dtype.kind != "i"
            or not np.isin(v, (-1, 0, 1)).all()
        ):
            raise ValueError("Invalid decision grid")
    function = np.zeros((2, 7, 10), dtype=np.int64)
    overall = np.zeros_like(function)
    different = np.zeros(2, dtype=np.int64)
    contrast = np.zeros((2, 32, 2, 8), dtype=np.int64)
    for mapping, request, slip, w in np.ndindex(2, 2, 2, 2):
        key = (slice(None),) * 3 + (mapping, request, slip, w)
        truth = 1 - 2 * (w if mapping == request else slip)
        overall += _credit(votes[key], truth).sum((1, 2))
        if mapping != request:
            continue
        v = paths[key]
        earned = _credit(v, truth)
        function += earned.sum((1, 2))
        different += (v[..., 0, 0] != v[..., 0, 5]).sum((1, 2))
        contrast += earned[..., 0, :1] - earned[..., 0, 1:9]
    adjusted, passed = _paired(contrast)
    return {
        "function": function / 1024,
        "accuracy": overall / 2048,
        "different": different,
        "adjusted": adjusted,
        "passed": passed,
    }


def _live(d, r):
    # Decode the preregistered row directly from the item index.
    rows, world = [], []
    for i in range(32):
        lang, owner, slip = i % 2, i // 2 % 2, i // 4 % 2
        start = 32 * i + 16 * lang + 12 * owner + 2 * slip
        rows.extend((start, start + 1))
        world.extend((i // 8 % 2,) * 2)
    np.testing.assert_array_equal(d["liveRows"], rows)
    np.testing.assert_array_equal(d["liveWorld"], world)
    ref = np.stack([r["off"][rows], r["logits"][0, 0, world, rows]])
    live, norm = r["liveLogits"], r["liveNorm"]
    if (
        live.shape != ref.shape
        or not np.isfinite(live).all()
        or norm.shape != (2, 64)
        or not np.isfinite(norm).all()
        or norm[0].any()
        or (norm[1] < 0).any()
        or not norm[1].any()
    ):
        raise ValueError("Malformed live trace")
    error = np.abs(live - ref)
    np.testing.assert_array_equal(error, r["liveError"])
    worst = error.max((1, 2))
    if (worst > 0.003).any():
        raise ValueError("Live replay exceeded tolerance")
    return worst


def _saturation(r):
    z, scale = r["channels"], r["scale"]
    if (
        z.shape != (2, 7, 1024, 4)
        or not np.isfinite(z).all()
        or scale.shape != (7, 4, 2, 1024, 2)
        or not np.isfinite(scale).all()
        or scale.min() < 0
        or scale.max() > 2
    ):
        raise ValueError("Malformed relation channels or scales")
    # Inspect both displays of the 512 requests for a function. Only the
    # alternating relation channels participate, never the episode channels.
    rows = [i for i in range(1024) if i // 8 % 2 == i // 4 % 2]
    active = z[:, 0][:, rows, 1::2] != 0
    weights = scale[0, 0][:, rows].astype(np.float64)
    values = weights[active]
    rate = np.mean((values <= 0.01) | (values >= 1.99)) if values.size else 0.0
    std = np.zeros(2)
    count = active.sum(axis=(0, 1))
    for j in range(2):
        if count[j]:
            std[j] = weights[..., j][active[..., j]].std()
    ok = (rate < 0.05) and (std >= 0.05).all() and (count > 0).all()
    return count, rate, std, ok


def diagnostics(d, raw):
    active, extreme, spread, unsaturated = zip(
        *(_saturation(r) for r in raw), strict=True
    )
    return {
        "live": np.stack([_live(d, r) for r in raw]),
        "active": np.array(active),
        "extreme": np.array(extreme),
        "spread": np.array(spread),
        "unsaturated": np.array(unsaturated),
    }


def verify(d, raw, z, y):
    fresh = decisions(d, raw)
    _check({k: z[k] for k in fresh}, fresh)
    paths = fresh["paths"]
    for j, k in ((0, 5), (1, 4)):
        np.testing.assert_array_equal(paths[..., j, :], paths[..., ::-1, k, :])
    np.testing.assert_array_equal(paths[..., 0, :], paths[..., 3, :])
    result = recount(fresh)
    stats = diagnostics(d, raw)
    live = stats.pop("live")
    _check({"live": z["stats"][:, -2:]}, {"live": live})
    result.update(stats)
    _check({k: y[k] for k in result}, result)
    return dict(result, live=live)


def report():
    import rtm_repair_memocenter_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7551])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7552)]
    z = io.load(src.file(7554, "policy"), pins[7554])
    y = io.load(src.file(7555, "score"), pins[7555])
    return {
        "run": 7556,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7551, 7556)],
        "layout": "Replay seven history states and ten readouts. Check function and routed accuracy, disagreement with the fixed training mean, sixteen Holm-adjusted contrasts, active relation scales and paired live errors.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memocenter_data as src

    src.io.save(src.file(7556, "verify"), *report())
