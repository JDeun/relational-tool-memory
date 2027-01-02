"""R9537. Supply the same side-invariant relevance cues to all paired paths."""

import numpy as np
import rtm_repair_memodayclausegate_data as m
import rtm_repair_memodaytailgate_fit as detector
from rtm_repair_memodayearlygate_policy import decode
from rtm_repair_memodaymixfit_fit import heads


def combine(hint, margin):
    if not np.isin(hint, (-1, 0, 1)).all() or not np.isfinite(margin).all():
        raise ValueError("Invalid cue or detector")
    return np.where(hint[:, None] == 0, margin > 0, hint[:, None] > 0)


def report():
    previous = m.e.read(9523)
    use = combine(
        m.read(9536)["hint"],
        np.stack([detector.read(9498)["margin"], previous["margin"]]),
    )
    scores = previous["scores"].copy()
    reader = m.previous.read(9486)
    for i in range(2):
        # A synthetic constant detector only exposes both branches. It does not fit data.
        width = reader["qg"[i] + "_avgX_w"].shape[-1]
        always = {
            "relevant_loc": np.zeros((2, width)),
            "relevant_sd": np.ones((2, width)),
            "relevant_w": np.zeros((2, width)),
            "relevant_bias": np.ones(2),
        }
        opened = decode(m.e.read(9521 + i), heads(reader, i), always)["scores"]
        base = opened[2]
        for dst, src in ((0, 0), (3, 3), (4, 4), (7, 1)):
            scores[i, dst] = np.where(use[1, i], opened[src], base)
        scores[i, 1] = previous["scores"][i, 0]
        scores[i, 8] = scores[i, 0, ::-1]
        scores[i, 9] = scores[i, 0]
    return {
        "run": 9537,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9486, 9498, 9521, 9522, 9523, 9536)],
        "arms": m.ARMS,
        "layout": "Which questions permit memory by panel and model. New panel scores with common cues and fallback. No history or answer labels.",
    }, {"use": use, "scores": scores}


if __name__ == "__main__":
    m.io.save(m.file(9537, "policy"), *report())
