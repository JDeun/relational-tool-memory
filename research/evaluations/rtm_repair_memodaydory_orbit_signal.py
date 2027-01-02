"""Preserve the orientation of opposing settings before the first measured MLP."""

import numpy as np
from rtm_repair_memodaydory_shift_signal import direct, features, separate
from rtm_repair_memodaydory_site_fit import _unit


def propose(p, h, e, heads, single=False):
    f = features(p, h, e)
    mean, diff = separate(f)
    w = heads["read"][0]
    u = direct(h, w)
    g = f @ heads["g"]
    m, raw = (mean @ heads["ma"]).repeat(2, axis=0).T
    a = np.clip(raw, 0, 1)
    amplitude = _unit(diff) @ heads["d"]
    d = np.column_stack((amplitude, -amplitude)).ravel()
    b = (1 - a) * m + a * d
    t = (g + b) / 2
    strong = g * b > 0
    trust = (e * g > 0) & (e * u > 0)
    valid = p.any(axis=1) & h.any(axis=1)
    if not single:
        trust &= e * b > 0
        valid = valid.reshape(-1, 2).all(axis=1).repeat(2)
    selected = ~trust & valid
    target = g if single else np.where(strong, t, (t + u) / 2)
    norm = np.linalg.norm(w)
    v = w / norm if norm else np.zeros_like(w)
    x = _unit(h.astype(float))
    _, contrast = separate(x)
    r = contrast - (contrast @ v)[:, None] * v
    r -= (r @ v)[:, None] * v
    r[np.linalg.norm(r, axis=1) < 1e-12] = 0
    unit = _unit(r)
    r = np.stack((unit, -unit), axis=1).reshape(h.shape)
    length = np.linalg.norm(h.astype(float), axis=1)
    along = (
        np.zeros_like(h, dtype=float)
        if norm == 0
        else ((target - u) / norm)[:, None] * v
    )
    mixed = along if single else along + (0.05 * a)[:, None] * r

    def limit(z):
        raw = np.linalg.norm(z, axis=1)
        scale = np.where(selected & (norm > 0), 0.05 / np.maximum(raw, 0.05), 0.0)
        step = (z * (scale * length)[:, None]).astype(np.float32)
        step[step == 0] = 0.0
        return step

    return {
        "u": u,
        "g": g,
        "m": m,
        "d": d,
        "a": a,
        "b": b,
        "t": t,
        "target": target,
        "strong": strong,
        "selected": selected,
        "delta": limit(mixed),
        "linearDelta": limit(along),
        "radius": np.linalg.norm(mixed, axis=1),
        "orthogonal": r.astype(np.float32),
    }


def scalar(h, late, e, s, heads):
    w = heads["read"][0]
    result = {
        "yes": np.ones(8, bool),
        "no": np.zeros(8, bool),
        "recent": e > 0,
        "sum": s["m"] + s["d"] > 0,
    }
    result.update({k: s[k] > 0 for k in ("u", "g", "b", "t", "target")})
    z = direct(late, w)
    now = direct(h + s["delta"], w)
    result["immediate"] = now > 0
    result["virtual"] = direct(late + s["delta"], w) > 0
    result["output"] = z + (now - s["u"]) > 0
    result["rawOutput"] = z + np.where(s["selected"], s["target"] - s["u"], 0.0) > 0
    result["late"] = z > 0
    return result
