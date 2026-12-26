"""R7808. Single-presentation accuracy and swap invariance per task family."""

import numpy as np
import rtm_repair_memofield_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "24e916ead46f0b7a1a395fbae6c532902a9595d146569563a54aa8521ec9ffaa"
COMMIT = "fa5cac1eed367ae1f6756482ecc88a865103ed82"
DEST = src.file(7808, "score")


def evaluate(z, raw):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 2, 10) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Wrong predictions")
    points = (1 + v * np.array([[1, -1], [-1, 1]])[..., None]) / 2
    groups = points.reshape(2, 16, 4, 2, 2, 2, 10).mean((2, 3, 4, 5))
    overall = groups.mean(1)
    domain = groups.reshape(2, 2, 8, 10).mean(2)
    language = points.mean((1, 3, 4))
    disagreement = (v[..., 0, :] != -v[..., 1, :]).mean((1, 2, 3))
    gain = groups[..., :1] - groups[..., 1:3]
    against = groups[..., :1] - groups[..., 3:9]
    a = adjusted(gain)
    b = adjusted(against)
    keep = (
        (overall[:, 0] >= 0.60)
        & (gain.mean(1) >= 0.02).all(1)
        & (language[:, :, 0] > language[:, :, 1]).all(1)
        & (domain[:, :, 0] - domain[:, :, 1] >= -0.01).all(1)
        & (a <= 0.05).all(1)
    )
    superior = keep & (against.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
    force = np.stack([r["force"] for r in raw])
    ordinary = np.stack([r["control"][:, 0] for r in raw])
    if force.shape != (2, 24, 3) or ordinary.shape != (2, 24):
        raise ValueError("Missing general tests")
    kl = force[:, :, 0].mean(1)
    changed = (force[:, :, 1] != force[:, :, 2]).mean(1)
    preserved = (ordinary == 0).all(1) & (kl <= 0.02) & (changed <= 0.05)
    return {
        "groups": groups,
        "overall": overall,
        "domain": domain,
        "language": language,
        "disagreement": disagreement,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
        "preserved": preserved,
        "kl": kl,
        "changed": changed,
    }


def report():
    if PINS[7807] != LOCK:
        raise ValueError("Changed choices")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7805)]
    return {
        "run": 7808,
        "registration": src.REG,
        "sources": [PINS[7805], PINS[7806], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Score each presentation once. Average within sixteen families. Holm corrections over four and twelve comparisons. Preservation is tested separately.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
