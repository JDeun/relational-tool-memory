"""R7976. Paired differences at identical call and acceptance decisions."""

import numpy as np
import rtm_repair_memotransferaccept_policy as noisy
import rtm_repair_memotransfergap_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "5e2b08d6492e1839ff637385df27fc8112a8c6d305d6af6a49fe0df844e2c627"
COMMIT = "6c4ea4385b57c109463aaf2271f9e3eacc40ce28"
DEST = p.file(7976, "score")


def evaluate(b, c, x):
    old = b["groups"]
    news = c["groups"]
    if old.shape != (2, 16, 5, 17, 7) or news.shape != (2, 16, 5, 4, 17, 7):
        raise ValueError("Unexpected records")
    for u in range(4):
        np.testing.assert_allclose(
            old[..., 6], news[:, :, :, u, :, 2], atol=1e-12, rtol=0
        )
    np.testing.assert_allclose(old[..., 0], news[:, :, :, 0, :, 1], atol=1e-12, rtol=0)
    before = old.mean(2)[..., [6, 1, 0]].swapaxes(-1, -2)
    records = np.concatenate((before, news[..., 0].mean((2, 3))[:, :, None, :]), 2)
    if not np.isfinite(records).all():
        raise ValueError("Nonfinite rates")
    internal, removed, direct, masked = np.moveaxis(records[..., x["pairs"]], -1, 0)
    i = internal - removed
    d = direct - masked
    full = internal - direct
    off = removed - masked
    gap = i - d
    np.testing.assert_allclose(gap, full - off, atol=1e-12, rtol=0)
    table = np.stack((i, d, full, off, gap), -1)
    corrected = adjusted(gap.reshape(2, 16, -1)).reshape(2, 4, 4)
    joint = gap[:, :, 2, 3]
    return {
        "contrasts": table,
        "summary": table.mean(1),
        "adjusted": corrected,
        "omit": (joint.sum(1, keepdims=True) - joint) / 15,
    }


def report():
    if PINS[7975] != LOCK:
        raise ValueError("Contrast changed")
    return {
        "run": 7976,
        "registration": p.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[n] for n in (7970, 7973, 7975)],
        "conditions": p.CONDITIONS,
        "elements": p.ELEMENTS,
        "layout": "Model, field, condition, element and I,D,F,A,I-D. Holm over all 32 interaction contrasts. Omit removes one field at a time in learned exact, joint. Descriptive only.",
    }, evaluate(
        io.load(p.src.file(7970, "score"), PINS[7970]),
        io.load(noisy.file(7973, "score"), PINS[7973]),
        io.load(p.DEST, LOCK),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
