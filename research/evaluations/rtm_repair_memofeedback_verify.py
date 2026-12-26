"""R7541. Independent replay of frozen feedback decisions and paired style tests."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memoabstain_verify import _sigmoid
from rtm_repair_memobranch_verify import _headers, _vote
from rtm_repair_memofrozen_verify import _tail

_LAYOUT = (32, 2, 2, 2, 2, 2)


def _contrast(r, key, shape):
    a = np.asarray(r[key])
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key} capture")
    x = a.astype(float, copy=False)
    return x[..., 0] - x[..., 1]


def _cosine(phi):
    phi = np.asarray(phi, dtype=float)
    if (
        phi.ndim != 4
        or phi.shape[:3] != (32, 3, 2)
        or not phi.shape[3]
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Invalid execution vectors")
    out = np.empty((32, 2, 7), dtype=np.int8)
    for item, (past, probe, query) in enumerate(phi):
        difference = query[0] - query[1]
        for w in range(2):
            a, b = past[w] @ difference, probe[w] @ difference
            c, d = past[1 - w] @ difference, probe[1 - w] @ difference
            out[item, w] = _vote(
                np.array(
                    [
                        (a + b) / 2,
                        (c + b) / 2,
                        b,
                        (a + b) / 2,
                        (a + d) / 2,
                        (c + d) / 2,
                        a,
                    ]
                )
            )
    return out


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
    paths = np.empty((2, *_LAYOUT, 7, 9), dtype=np.int8)
    for m, r in enumerate(raw):
        name = _contrast(r, "name", (32, 2, 2, 2, 2))
        query = name[..., 0] - name[..., 1]
        first = np.where(owner[..., None], -query[:, :, None, :], query[:, :, None, :])
        prob[m] = _sigmoid(first * slope[m, None, :, None, None])
        follow[m] = (query[:, :, None, :] < -1e-12) == owner[..., None]
        base = _contrast(r, "off", (1024, 2))
        off = base[::2] - base[1::2]
        ab = _contrast(r, "logits", (7, 6, 2, 1024, 2))
        gap = ab[..., ::2] - ab[..., 1::2]
        for row, idx in enumerate(np.ndindex(_LAYOUT[:-1])):
            dst = paths[m][idx]
            paired = gap[..., row].transpose(2, 0, 1)
            dst[..., :6] = _vote(paired - off[row])
            dst[..., 3] = _vote(paired[..., 3])
            dst[..., 6] = cos[idx[0]]
            dst[..., 7] = _vote(off[row])
            dst[..., 8] = _vote(paired[..., 0])
    use = prob * 0.75 > 0.5
    copy = np.array([1, -1], dtype=np.int8)[:, None, None, None]
    votes = np.where(use[..., None, None, None, None], paths, copy)
    return {"use": use, "follow": follow, "prob": prob, "paths": paths, "votes": votes}


def _paired(contrast):
    # Fourteen two-sided tests, with each style flipped jointly across tasks.
    style = (contrast[:, :16] + contrast[:, 16:]).sum(2)
    p = np.empty((2, 7))
    for m, j in np.ndindex(p.shape):
        p[m, j] = _tail(style[m, :, j])
    order = np.argsort(p.ravel())
    adj = np.empty(14)
    adj[order] = np.minimum(
        1, np.maximum.accumulate(p.ravel()[order] * np.arange(14, 0, -1))
    )
    adjusted = adj.reshape(2, 7)
    lang = contrast.sum(1)
    passed = (adjusted <= 0.05) & (lang > 0).all(1) & (100 * lang.sum(1) >= 2 * 1024)
    return adjusted, passed


def _credit(vote, truth):
    return np.where(vote == 0, 1, 2 * (vote == truth))


def recount(z):
    paths, votes = z["paths"], z["votes"]
    for v in (paths, votes):
        if (
            v.shape != (2, *_LAYOUT, 7, 9)
            or v.dtype.kind != "i"
            or not np.isin(v, (-1, 0, 1)).all()
        ):
            raise ValueError("Invalid decision grid")
    function = np.zeros((2, 7, 9), dtype=np.int64)
    overall = np.zeros_like(function)
    different = np.zeros(2, dtype=np.int64)
    contrast = np.zeros((2, 32, 2, 7), dtype=np.int64)
    for mapping, request, slip, w in np.ndindex(2, 2, 2, 2):
        key = (slice(None),) * 3 + (mapping, request, slip, w)
        truth = 1 - 2 * (w if mapping == request else slip)
        overall += _credit(votes[key], truth).sum((1, 2))
        if mapping != request:
            continue
        v = paths[key]
        earned = _credit(v, truth)
        function += earned.sum((1, 2))
        different += (v[..., 0, 0] != v[..., 0, 4]).sum((1, 2))
        contrast += earned[..., 0, :1] - earned[..., 0, 1:8]
    adjusted, passed = _paired(contrast)
    return {
        "function": function / 1024,
        "accuracy": overall / 2048,
        "different": different,
        "adjusted": adjusted,
        "passed": passed,
    }


def verify(d, raw, z, y):
    fresh = decisions(d, raw)
    _check({k: z[k] for k in fresh}, fresh)
    result = recount(fresh)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memofeedback_data as src

    io, pins = src.io, src.PINS
    d = io.load(src.DEST, pins[7536])
    raw = [io.load(src.file(n, m), pins[n]) for n, m in enumerate(src.MODELS, 7537)]
    z = io.load(src.file(7539, "policy"), pins[7539])
    y = io.load(src.file(7540, "score"), pins[7540])
    return {
        "run": 7541,
        "registration": src.REG,
        "sources": [pins[n] for n in range(7536, 7541)],
        "layout": "Rebuild seven memory conditions and nine votes from raw displays. Verify known-function and conditional accuracy, disabled-scale disagreements and fourteen Holm-adjusted two-sided style contrasts.",
    }, verify(d, raw, z, y)


if __name__ == "__main__":
    import rtm_repair_memofeedback_data as src

    src.io.save(src.file(7541, "verify"), *report())
