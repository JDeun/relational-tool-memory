"""R9632. Compare selective suppression with no source and whole suppression."""

import numpy as np
import rtm_repair_memodaycausesplit_data as m
import rtm_repair_memodaycausewrite_data as prev
from rtm_repair_memodaycausewrite_score import outcomes
from rtm_repair_memodaytwinnative_score import contrasts


def evaluate(context, groups, restored, prob, labels):
    gain, ci = contrasts(context)
    positive = (ci[:, 0, :, 0] > 0) & (gain[:, 1] >= -1)
    wins = positive & (gain[:, 0] >= 8)
    selected = positive & (gain[:, 0] >= 1)
    right = (prob >= 0.5) == (labels[..., 0] != labels[..., 1])
    subsets = right.reshape(2, 2, 2, 4, 16).mean((1, 3, 4))
    return {
        "context": context,
        "groupSum": groups,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "restored": restored,
        "accuracy": np.column_stack((right.mean((1, 2)), subsets)),
        "separated": restored & selected[:, [1, 8, 9]].all(1),
        "improved": restored & wins[:, [2, 14]].all(1),
        "direct": restored & wins[:, 3:8].all(1),
        "superior": restored & wins[:, 1:].all(1),
    }


def report():
    labels = prev.focus.labels(prev.read(9617)["index"]).reshape(16, 16, 2)
    policy = prev.read(9624) | m.read(9631)
    probs = np.stack([m.read(n)["prob"] for n in (9629, 9630)])
    return {
        "run": 9632,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9617, 9618, 9624, 9629, 9630, 9631)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Stale DP, paired independent/shared errors. Gains from masking only the signed component. Same evaluation as R9625. Relevance accuracy by model over all, first and last four contexts per domain.",
    }, evaluate(*outcomes(policy, prev.read(9618)["truth"], labels), probs, labels)


if __name__ == "__main__":
    m.io.save(m.file(9632, "score"), *report())
