"""R9600. Matched graded routes on the R9586 panel."""

import numpy as np
import rtm_repair_memodaymixgain_fit as m
import rtm_repair_memodayselectgain_data as panel
from rtm_repair_memodayselectgain_score import evaluate, outcomes


def accuracy(prob, labels):
    success = (prob >= 0.5) == (labels[..., 0] != labels[..., 1])
    ordinary = np.arange(16) % 8 < 4
    return np.stack(
        [success[:, mask].mean((1, 2)) for mask in (slice(None), ordinary, ~ordinary)],
        1,
    )


def report():
    labels = panel.focus.labels(panel.read(9586)["index"]).reshape(16, 16, 2)
    data = m.read(9599)
    data["ticks"] = panel.read(9593)["ticks"]
    return {
        "run": 9600,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9586, 9587, 9593, 9599)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Same DP transcripts as R9594. Accuracy over all edges, ordinary and paraphrased subsets. Same matched context and history draws. Does not time the new path.",
    }, evaluate(
        *outcomes(data, panel.read(9587)["truth"], labels),
        accuracy(data["prob"], labels),
    )


if __name__ == "__main__":
    m.io.save(m.file(9600, "score"), *report())
