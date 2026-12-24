"""R9713. Project only predicted relevant answers onto the odd part."""

import numpy as np
import rtm_repair_memodayoddread_data as m


def project(scores, prob):
    if (
        scores.shape != (15, 3, 3, 16, 16)
        or scores.dtype != np.float32
        or prob.shape != (16, 16)
        or not np.isfinite(scores).all()
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("Expected 15 paths and one valid relevance grid")
    out = scores.copy()
    contrast = (scores[:, :, 2] - scores[:, :, 0]) * 0.5
    active = (prob >= 0.5) & (np.arange(15)[:, None, None, None] != 7)
    for idx, sign in ((0, -1), (2, 1)):
        out[:, :, idx] = np.where(active, sign * contrast, scores[:, :, idx])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite difference")
    return out


def apply_projection(base, raws):
    scores = np.stack(
        [project(base["scores"][i], raws[i]["prob"][0]) for i in range(2)]
    )
    return {"scores": scores, "indices": base["indices"], "prior": base["prior"]}


def report():
    out = apply_projection(m.prev.read(9708), [m.prev.read(n) for n in (9706, 9707)])
    return m.meta(
        9713,
        [9706, 9707, 9708],
        "Common component removed only on predicted changes. Unmodified neutral and off responses. No outcomes.",
        arms=m.ARMS,
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9713, "seal"), *report())
