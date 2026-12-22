"""R7757. Apply the R7741 gates unchanged and diagnose question sensitivity."""

import numpy as np
import rtm_repair_memocontext_score as prior
import rtm_repair_memoresidual_policy as p

io, PINS, src = p.io, p.PINS, p.src
LOCK = "35101591136d192b96e3da0d05e9dea77b7c899d2672895355a035f14e282042"
COMMIT = "da1f1b0355b1bc3686083d0912f20ca9682df781"
DEST = src.file(7757, "score")


def evaluate(z, raw):
    y = prior.evaluate(z, raw)
    scale = np.stack([r["gain"][0] for r in raw]).astype(float)
    if scale.shape != (2, 1024, 3) or not np.isfinite(scale).all():
        raise ValueError("Invalid gains")
    changes = (z["vote"][..., :1] != z["vote"][..., 24:27]).sum((1, 2))
    spread = np.ptp(scale, axis=1)
    sensitivity = (spread.max(1) > 0.05) & (changes[:, 1:] > 0).all(1)
    panel = scale.reshape(2, 64, 16, 3)
    return dict(
        **y,
        scaleRange=spread,
        scaleMean=scale.mean(1),
        betweenTask=panel.mean(2).std(1),
        withinTask=panel.std(2).mean(1),
        changes=changes,
        sensitivity=sensitivity,
    )


def report():
    if LOCK != PINS[7756]:
        raise ValueError("Altered decision file")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7754)]
    return {
        "run": 7757,
        "registration": src.REG,
        "sources": [PINS[7754], PINS[7755], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7741 score and Holm families. Additional ranges and decision changes versus unit, cross-domain and within-domain gains. Sensitivity and utility are distinct.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())
