"""R9599. Apply the historical classifier and seal every paired alternative."""

import numpy as np
import rtm_repair_memodaymixgain_fit as m
import rtm_repair_memodayselectgain_data as panel
from rtm_repair_memodayclausegate_data import decisions
from rtm_repair_memodaymixfit_fit import heads


def infer(x, params):
    rows = []
    for i in range(2):
        p = np.empty((64, 4))
        for lang in (0, 1):
            loc, sd, w, b = (params[key][i, lang] for key in ("loc", "sd", "w", "bias"))
            y = (x[i, lang::2] - loc) / sd
            p[lang::2] = 0.5 + 0.5 * np.tanh(0.5 * (y @ w + b))
        rows.append(p.reshape(16, 16))
    return np.stack(rows)


def levels(prob):
    if prob.shape != (2, 16, 16) or not ((0 <= prob) & (prob <= 1)).all():
        raise ValueError("Expected finite gate probabilities")
    return np.searchsorted([1 / 3, 2 / 3], prob, side="right").astype(np.uint8)


def graded(old, regular, high, level, prob):
    if (
        old.shape != (26, 3, 16, 16)
        or regular.shape != (8, 3, 16, 16)
        or high.shape != regular.shape
        or level.shape != (16, 16)
        or not np.isin(level, (0, 1, 2)).all()
    ):
        raise ValueError("Invalid edge strength")
    out = old.copy()
    # Retain untouched controls from the parallel binary selection study.
    for target, source in ((0, 0), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (23, 1)):
        out[target] = np.where(
            level == 0,
            regular[source, 1],
            np.where(level == 1, regular[source], high[source]),
        )
    out[8] = out[0, ::-1]
    out[9] = out[0]
    out[24] = np.where(prob >= 0.5, high[0], regular[0, 1])
    out[25] = old[0]
    return out


def report():
    base = panel.pair.read(9486)
    hint = decisions(panel.read(9586))
    old = panel.read(9593)
    raw = [panel.read(n) for n in (9591, 9592)]
    x = np.stack(
        [
            m.features(row["x"], heads(base, i), old["margin"][i, 1], hint)
            for i, row in enumerate(raw)
        ]
    )
    prob = infer(x, m.read(9598))
    level = levels(prob)
    scores = np.stack(
        [
            graded(old["scores"][i], row["pred"], row["boost"], level[i], prob[i])
            for i, row in enumerate(raw)
        ]
    )
    return {
        "run": 9599,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9486, 9586, 9591, 9592, 9593, 9598)],
        "arms": m.ARMS,
        "layout": "No label joins. Logistic probability and graded level per model, context and question pair. Sealed scores on R9593 hard and prior directions with the same levels for direct and internal paths.",
    }, {"scores": scores, "prob": prob, "level": level}


if __name__ == "__main__":
    m.io.save(m.file(9599, "policy"), *report())
