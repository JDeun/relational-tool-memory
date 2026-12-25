"""Conditional response to input change, with individual and paired memory."""

import numpy as np
from rtm_repair_memodaydory_site_fit import _unit

SITES = (16, 20, 22, 25, 27, 31, 42)


def features(p, h, e):
    if (
        h.ndim != 2
        or not h.shape[1]
        or not len(h)
        or len(h) % 2
        or h.shape != p.shape
        or h.dtype != np.float32
        or p.dtype != np.float32
        or e.shape != (len(h),)
        or not np.isin(e, (-1, 1)).all()
        or not np.isfinite(h).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError(
            "Each setting requires two finite FP32 states and one signed observation"
        )
    x = _unit(h.astype(float))
    previous = _unit(p.astype(float))
    change = _unit(x - previous)
    prior = e.astype(float)[:, None]
    return np.concatenate(
        (x, previous, change, abs(change), prior, prior * change), axis=1
    )


def separate(f):
    return (f[::2] + f[1::2]) / 2, (f[::2] - f[1::2]) / 2


def direct(states, w):
    return _unit(states.astype(float)) @ w


def propose(p, h, e, heads, *, single=False):
    f = features(p, h, e)
    width = h.shape[1]
    expected = {
        "read": (len(SITES), width),
        "g": (f.shape[1],),
        "ma": (f.shape[1], 2),
        "d": (f.shape[1],),
    }
    if set(heads) != set(expected) or any(
        v.shape != expected[k] or v.dtype != np.float64 or not np.isfinite(v).all()
        for k, v in heads.items()
    ):
        raise ValueError("Missing or malformed transition weights")
    w = heads["read"][SITES.index(25)]
    u = direct(h, w)
    mean, diff = separate(f)
    g = f @ heads["g"]
    m, raw = (mean @ heads["ma"]).repeat(2, axis=0).T
    a = np.clip(raw, 0, 1)
    signed = diff @ heads["d"]
    d = np.stack((signed, -signed), axis=1).ravel()
    b = (1 - a) * m + a * d
    t = (g + b) / 2
    trust = (e * g > 0) & (e * b > 0) & (e * u > 0)
    if single:
        # Remove every partner contribution from both the routing and target.
        trust = (e * g > 0) & (e * u > 0)
    valid = p.any(axis=1) & h.any(axis=1)
    if not single:
        valid = valid.reshape(-1, 2).all(axis=1).repeat(2)
    selected = ~(trust & valid)
    strong = g * b > 0
    target = g if single else np.where(strong, t, (t + u) / 2)
    norm = np.linalg.norm(w)
    length = np.linalg.norm(h.astype(float), axis=1)
    desired = np.where(selected & valid, target - u, 0.0)
    gain = np.zeros_like(length) if norm == 0 else np.clip(desired / norm, -0.05, 0.05)
    direction = np.zeros_like(w) if norm == 0 else w / norm
    delta = ((gain * length)[:, None] * direction).astype(np.float32)
    delta[delta == 0] = 0.0
    if not np.isfinite(delta).all():
        raise ArithmeticError("Displacement overflow")
    return {
        "u": u,
        "g": g,
        "b": b,
        "m": m,
        "a": a,
        "d": d,
        "t": t,
        "target": target,
        "strong": strong,
        "selected": selected,
        "gain": gain,
        "delta": delta,
    }


def scalar(h, late, e, s, heads):
    """Same learned maps with no internal state intervention."""
    w = heads["read"]
    select = s["selected"]
    result = {
        "recent": e > 0,
        "yes": np.ones(len(e), bool),
        "no": np.zeros(len(e), bool),
    }
    for name in ("u", "g", "b", "t", "target"):
        result[name] = s[name] > 0
    result["sum"] = s["m"] + s["d"] > 0
    now = direct(h + s["delta"], w[SITES.index(25)])
    virtual = direct(late + s["delta"], w[SITES.index(31)])
    z = direct(late, w[SITES.index(31)])
    for name, value in (
        ("immediate", now),
        ("virtual", virtual),
        ("output", z + now - s["u"]),
        ("late", z),
        ("rawOutput", z + s["target"] - s["u"]),
    ):
        result[name] = np.where(select, value > 0, e > 0)
    return result
