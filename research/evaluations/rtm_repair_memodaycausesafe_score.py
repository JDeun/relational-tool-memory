"""R9646. Measure how much real evidence is lost by demanding observed disagreement."""

import numpy as np
import rtm_repair_memodaycausesafe_policy as m
import rtm_repair_memodaycausesplit_data as split
import rtm_repair_memodaycausewrite_data as orig
from rtm_repair_memodaytwinnative_score import contrasts


def evaluate(scores, policy, truth, labels):
    n = len(truth)
    indices = policy["indices"]
    if (
        indices.shape != (5, n, 2, 2, 4, 32)
        or indices.dtype != np.uint8
        or indices.max() > 8
    ):
        raise ValueError("Invalid response lookup")
    restored = np.asarray(np.array_equal(indices[..., :2, :], indices[..., 2:, :]))
    side = (truth[:, None] < 0).astype(int)
    ctx = np.arange(32) % 16
    context = np.empty((2, 2, 2, 3, 5, n, 16))
    for study, model, j in np.ndindex(2, 2, 3):
        grid = scores[study, model, (0, 3, 4)[j]].reshape(9, 16, 16)
        table = ((grid[..., None] > 0) == labels).sum(-2, dtype=np.int8)
        hits = table[indices[..., 1, :], ctx, side]
        grouped = hits.reshape(5, n, 2, 2, 2, 16).sum(-2).mean(-2)
        context[study, model, :, j] = grouped.transpose(2, 0, 1, 3)
    gain, ci = contrasts(context)
    useful = (
        restored
        & (gain[:, :, 1, :, 1] >= 1)
        & (ci[:, :, 1, :, 1, 0] > 0)
        & (gain[:, :, 0, :, 1] >= -1)
    )
    return {
        "context": context,
        "restored": restored,
        "mean": context.sum(-1).mean(-1),
        "gain": gain[..., 1:],
        "ci": ci[..., 1:, :],
        "useful": useful,
        "coverage": policy["diverse"][..., 1].sum(0),
    }


def report():
    labels = orig.focus.labels(orig.read(9617)["index"]).reshape(16, 16, 2)
    scores = np.stack((orig.read(9624)["scores"], split.read(9631)["scores"]))
    return {
        "run": 9646,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9617, 9624, 9631, 9644, 9645)],
        "arms": m.ARMS,
        "seed": 946101,
        "layout": "Full/split, model, independent/shared, internal/X/Z, fallback arm. Gains and intervals are safe versus each other arm. Coverage counts transcripts with some discordant pair by error condition and twin.",
    }, evaluate(scores, m.read(9645), m.read(9644)["truth"], labels)


if __name__ == "__main__":
    m.io.save(m.file(9646, "score"), *report())
