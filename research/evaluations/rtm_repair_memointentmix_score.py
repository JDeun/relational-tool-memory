"""R7793. Assess signed cross-domain combinations, separating cost controls."""

import numpy as np
import rtm_repair_memointentmix_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "718933d9827e8bbbcf77921194f74d507cfe234824378c8597e0fa41aa51b898"
COMMIT = "5cacd3e965802f73dbe901aaaeb7c3ac71632a5d"
DEST = p.file(7793, "score")


def evaluate(z):
    v = z["vote"]
    if v.shape != (2, 64, 2, 2, 6) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid decisions")
    points = (1 + v * np.array([1, -1])[:, None]) / 2
    item = points.mean((2, 3))
    groups = item.reshape(2, 16, 4, 6).mean(2)
    overall = groups.mean(1)
    language = points.mean((1, 3))
    domain = groups.reshape(2, 2, 8, 6).mean(2)
    gain = groups[..., :1] - groups[..., 4:5]
    direct = groups[..., :1] - groups[..., 1:3]
    a = adjusted(gain)[:, 0]
    b = adjusted(direct)
    keep = (
        (overall[:, 0] >= 0.70)
        & (gain.mean(1)[:, 0] >= 0.02)
        & (language[:, :, 0] > language[:, :, 4]).all(1)
        & (domain[:, :, 0] - domain[:, :, 4] >= -0.01).all(1)
        & (a <= 0.05)
    )
    superior = keep & (direct.mean(1) >= 0.02).all(1) & (b <= 0.05).all(1)
    return {
        "groups": groups,
        "overall": overall,
        "language": language,
        "domain": domain,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def report():
    if PINS[7792] != LOCK:
        raise ValueError("Changed transfer fit")
    return {
        "run": 7793,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Cross-domain screening. Six settings, not a test of six independent fits. Each domain supplies the other fit.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
