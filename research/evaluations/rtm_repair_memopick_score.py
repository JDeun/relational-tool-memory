"""R7844. Compare learned and fixed trust under clean and degraded observations."""

import numpy as np
import rtm_repair_memopick_policy as p
from rtm_repair_memoretrust_score import adjusted

src, io, PINS = p.src, p.io, p.PINS
LOCK = "554bb3d2ad25efc3f84bc42f90b6424da4d42cddd74ddddbd048c30673227afb"
COMMIT = "a8186e2d12427ce78f241e29bb81f8e156d1ad6f"
DEST = src.file(7844, "score")


def conditional(v, drift, q):
    if v.shape != (2, 64, 2, 2, 2, 11) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid votes")
    result = np.zeros((2, 64, 2, 11))
    for truth, old_error, new_error in np.ndindex(2, 2, 2):
        probability = (
            (drift if old_error else 1 - drift) * (1 - q if new_error else q) / 2
        )
        answer = v[:, :, :, truth ^ old_error, truth ^ new_error]
        result += probability * (1 + (1 - 2 * truth) * answer) / 2
    return result


def evaluate(z, raw):
    v = z["vote"]
    x = np.stack([conditional(v, 0, 1), conditional(v, 0.25, 0.9)], 3)
    rows = x.mean(2).reshape(2, 16, 4, 2, 11)
    g = rows.mean(2)
    overall = g.mean(1)
    ambiguous = rows[:, :, :2].mean((1, 2))
    family = g.mean(2)
    diff = family[:, :, 0] - family[:, :, 4]
    direct = family[:, :, :1] - family[:, :, [1, 2, 3, 8, 9, 10]]
    a = adjusted(diff[..., None]).ravel()
    b = adjusted(direct)
    amb = (ambiguous[:, :, 0] - ambiguous[:, :, 4]).mean(1)
    keep = (a <= 0.05) & (diff.mean(1) >= 0.02) & (amb >= -0.01)
    superior = (b <= 0.05).all(1) & (direct.mean(1) >= 0.02).all(1)
    control = np.stack([r["control"] for r in raw])
    if control.shape != (2, 48, 4) or not np.isfinite(control).all():
        raise ValueError("Missing general prompts")
    kl = control[:, :, 1].mean(1)
    changed = (control[:, :, 2] != control[:, :, 3]).mean(1)
    preserved = (control[:, :, 0] == 0).all(1) & (kl <= 0.02) & (changed <= 0.05)
    return {
        "groups": g,
        "overall": overall,
        "ambiguous": ambiguous,
        "summary": overall.mean(1),
        "gain": diff.mean(1),
        "ambiguousGain": amb,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
        "preserved": preserved,
        "kl": kl,
        "changed": changed,
    }


def report():
    if PINS[7843] != LOCK:
        raise ValueError("Changed selections")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7841)]
    return {
        "run": 7844,
        "registration": src.REG,
        "sources": [PINS[7841], PINS[7842], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, environment (clean / 25 percent drift and 90 percent correct probe), readout. Uniform probe and version.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
