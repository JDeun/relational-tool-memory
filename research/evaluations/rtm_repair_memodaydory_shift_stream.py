"""Column-blocked projection of the paired layer-25 transition.

For N rows of width D and block width B, time is O(ND). Besides the inputs
and read-only heads, live arrays are a constant number of N x B FP64 tiles,
N x 4 scalar projections, O(N) norm and score vectors and the returned
D-vector. There is no packed feature matrix, full change or displacement.
Reduction order differs from a dense BLAS product at floating-point precision.
"""

import numpy as np
from rtm_repair_memodaydory_shift_signal import SITES


def _ranges(width, block):
    for start in range(0, width, block):
        yield slice(start, min(start + block, width))


def _validate(p, h, e, heads, block):
    if type(block) is not int or block < 1:
        raise ValueError("Require a positive integer block width")
    if (
        not all(isinstance(x, np.ndarray) for x in (p, h, e))
        or h.ndim != 2
        or min(h.shape) < 1
        or len(h) % 2
        or p.shape != h.shape
        or p.dtype != np.float32
        or h.dtype != np.float32
        or e.shape != (len(h),)
        or not np.isin(e, (-1, 1)).all()
    ):
        raise ValueError("Expected paired FP32 rows with signed prior observations")
    width = h.shape[1]
    size = 5 * width + 1
    shapes = {"read": (len(SITES), width), "g": (size,), "ma": (size, 2), "d": (size,)}
    if not isinstance(heads, dict) or heads.keys() != shapes.keys():
        raise ValueError("Expected the four transition heads")
    for key, shape in shapes.items():
        value = heads[key]
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.float64
            or value.shape != shape
        ):
            raise ValueError("Unexpected transition head layout")
        rows = value.T if key == "read" else value
        if any(not np.isfinite(rows[s]).all() for s in _ranges(len(rows), block)):
            raise ValueError("Nonfinite transition weight")


def _divisors(tile, n, width, block, *, raw_length=False):
    """Match max-first normalization, including unchanged zero rows."""
    scale = np.zeros(n)
    raw = np.zeros(n) if raw_length else None
    for s in _ranges(width, block):
        x = tile(s)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite endpoint")
        np.maximum(scale, np.abs(x).max(axis=1), out=scale)
        if raw_length:
            raw += (x * x).sum(axis=1)
    scale[scale == 0] = 1.0
    norm = np.zeros(n)
    for s in _ranges(width, block):
        x = tile(s)
        x /= scale[:, None]
        norm += (x * x).sum(axis=1)
    np.sqrt(norm, out=norm)
    valid = norm != 0
    norm[~valid] = 1.0
    return scale[:, None], norm[:, None], valid, np.sqrt(raw) if raw_length else None


def _add(projected, tile, heads, offset):
    weights = slice(offset, offset + tile.shape[1])
    projected[:, 0] += tile @ heads["g"][weights]
    projected[:, 1:3] += tile @ heads["ma"][weights]
    projected[:, 3] += tile @ heads["d"][weights]


def _row_divisors(p, h):
    """Match the dense last-axis length reduction without a dense FP64 batch."""

    def read(row):
        if not np.isfinite(row).all():
            raise ValueError("Nonfinite endpoint")
        scale = float(abs(row).max()) or 1.0
        row /= scale
        norm = float(np.linalg.norm(row, axis=0))
        divisor = norm or 1.0
        row /= divisor
        return scale, divisor, norm != 0

    n = len(h)
    lengths = np.empty(n)
    params = np.empty((3, 3, n))
    for i in range(n):
        now = h[i].astype(float)
        old = p[i].astype(float)
        lengths[i] = np.linalg.norm(now, axis=0)
        params[0, :, i] = read(old)
        params[1, :, i] = read(now)
        now -= old
        params[2, :, i] = read(now)

    def unpack(triple):
        return triple[0, :, None], triple[1, :, None], triple[2].astype(bool)

    return (*unpack(params[0]), *unpack(params[1]), lengths, *unpack(params[2])[:2])


def project(p, h, e, heads, block=128, *, row_norm=False):
    """Return the paired proposal factored into gain, length and direction."""
    _validate(p, h, e, heads, block)
    n, width = h.shape
    block = min(block, max(1, width // 2))
    if row_norm:
        ps, pn, pvalid, hs, hn, hvalid, length, cs, cn = _row_divisors(p, h)
    else:
        ps, pn, pvalid, _ = _divisors(
            lambda s: p[:, s].astype(np.float64), n, width, block
        )
        hs, hn, hvalid, length = _divisors(
            lambda s: h[:, s].astype(np.float64), n, width, block, raw_length=True
        )

    def endpoints(s):
        old = p[:, s].astype(np.float64)
        old /= ps
        old /= pn
        now = h[:, s].astype(np.float64)
        now /= hs
        now /= hn
        return now, old

    def change(s):
        now, old = endpoints(s)
        now -= old
        return now

    if not row_norm:
        cs, cn, _, _ = _divisors(change, n, width, block)
    w = heads["read"][SITES.index(25)]
    u = np.zeros(n)
    scores = np.zeros((n, 4))
    prior = e.astype(np.float64)[:, None]
    _add(scores, prior, heads, 4 * width)
    for s in _ranges(width, block):
        now, old = endpoints(s)
        u += now @ w[s]
        _add(scores, now, heads, s.start)
        _add(scores, old, heads, width + s.start)
        now -= old
        now /= cs
        now /= cn
        _add(scores, now, heads, 2 * width + s.start)
        np.abs(now, out=old)
        _add(scores, old, heads, 3 * width + s.start)
        now *= prior
        _add(scores, now, heads, 4 * width + 1 + s.start)

    # Linearity permits pairing only after the four scalar products per row.
    g = scores[:, 0].copy()
    common = (scores[::2, 1:3] + scores[1::2, 1:3]) / 2
    m = common[:, 0].repeat(2)
    a = np.clip(common[:, 1], 0, 1).repeat(2)
    signed = (scores[::2, 3] - scores[1::2, 3]) / 2
    d = np.column_stack((signed, -signed)).ravel()
    b = (1 - a) * m + a * d
    t = (g + b) / 2
    valid = (pvalid & hvalid).reshape(-1, 2).all(axis=1).repeat(2)
    trust = (e * g > 0) & (e * b > 0) & (e * u > 0)
    selected = ~(trust & valid)
    strong = g * b > 0
    target = np.where(strong, t, (t + u) / 2)
    desired = np.where(selected & valid, target - u, 0.0)
    norm = np.linalg.norm(w)
    gain = np.zeros(n) if norm == 0 else np.clip(desired / norm, -0.05, 0.05)
    direction = np.zeros_like(w) if norm == 0 else w / norm
    return {
        "u": u,
        "g": g,
        "m": m,
        "d": d,
        "a": a,
        "b": b,
        "t": t,
        "target": target,
        "selected": selected,
        "strong": strong,
        "gain": gain,
        "direction": direction,
        "length": length,
    }
