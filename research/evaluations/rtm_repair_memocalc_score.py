"""R7826. Compare arithmetic inference and ambiguity after an actual second call."""

import numpy as np
import rtm_repair_memocalc_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "667c4bf1e9d2189fe2d6f8e73a29167e36bd3b845cbd611dab342b373c6db3f3"
COMMIT = "90f7c609a9fbedeceed054f9be83cdf36612631c"
DEST = src.file(7826, "score")


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 64, 2, 4, 9) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid selections")
    scores = (1.0 + v * np.array([1.0, -1.0])[:, None, None]) / 2
    groups = scores.reshape(2, 16, 4, 2, 4, 9).mean((2, 3))
    ties = (v == 0).reshape(2, 16, 4, 2, 4, 9).mean((2, 3))
    overall = groups.mean(1)
    ambiguous = scores[:, ::4].mean((1, 2))
    np.testing.assert_array_equal(ambiguous[:, 0], 0.5)
    primary = groups[:, :, [0, 2]]
    gain = primary[..., 0] - primary[..., 6]
    tiechange = (ties[..., 0] - ties[..., 6]).mean(1)[:, [0, 2]]
    a = adjusted(gain)
    keep = (gain.mean(1) >= 0.05).all(1) & (tiechange < 0).all(1) & (a <= 0.05).all(1)
    against = primary[..., :1] - primary[..., [1, 2, 3, 4, 5, 7, 8]]
    b = adjusted(against.reshape(2, 16, 14)).reshape(2, 2, 7)
    superior = (against.mean(1) >= 0.02).all((1, 2)) & (b <= 0.05).all((1, 2))
    joint = groups[:, :, 2, 0] - groups[:, :, 0, 0]
    c = adjusted(joint[..., None]).ravel()
    verify = (joint.mean(1) >= 0.05) & (ambiguous[:, 2, 0] >= 0.65) & (c <= 0.05)
    control = np.stack([r["control"] for r in raw])
    if control.shape != (2, 24, 4) or not np.isfinite(control).all():
        raise ValueError("Missing controls")
    kl = control[:, :, 1].mean(1)
    changed = (control[:, :, 2] != control[:, :, 3]).mean(1)
    preserved = (control[:, :, 0] == 0).all(1) & (kl <= 0.02) & (changed <= 0.05)
    return {
        "groups": groups,
        "ties": ties,
        "overall": overall,
        "ambiguous": ambiguous,
        "adjusted": a,
        "againstDirect": b,
        "probeAdjusted": c,
        "gain": gain.mean(1),
        "probeGain": joint.mean(1),
        "keep": keep,
        "superior": superior,
        "verify": verify,
        "preserved": preserved,
        "kl": kl,
        "changed": changed,
    }


def report():
    if PINS[7825] != LOCK:
        raise ValueError("Predictions changed")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7823)]
    return {
        "run": 7826,
        "registration": src.REG,
        "sources": [PINS[7823], PINS[7824], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, evidence H/P/J/F, path. Half credit for ties. Separate Holm families for original evidence, other controls and the added probe.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
