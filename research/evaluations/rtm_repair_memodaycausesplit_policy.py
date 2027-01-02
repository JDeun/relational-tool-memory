"""R9631. Freeze whole-write and selective suppression before any target join."""

import numpy as np
import rtm_repair_memodaycausesplit_data as m
import rtm_repair_memodaycausewrite_data as before


def assemble(original, common, prob):
    if (
        original.shape != (24, 3, 3, 16, 16)
        or common.shape != (3, 6, 16, 16)
        or prob.shape != (16, 16)
        or not ((prob >= 0) & (prob <= 1)).all()
        or not np.isfinite(common).all()
        or not np.isfinite(original).all()
    ):
        raise ValueError(
            "Expected finite explanation grids and relevance probabilities"
        )
    candidate = original.copy()
    keep = prob >= 0.5
    for column, idx in enumerate((0, 3, 4, 5, 6, 7)):
        only = np.broadcast_to(common[:, column, None], original[idx].shape).copy()
        only[:, 1] = original[idx, :, 1]
        candidate[idx] = np.where(keep, original[idx], only)
        if idx == 0:
            candidate[1] = only
    candidate[8] = np.where(keep, original[0], original[2])
    candidate[9] = original[0]
    candidate[10] = candidate[0, 2]
    candidate[11] = candidate[0, [1, 0, 2]]
    candidate[12] = candidate[10]
    candidate[13] = candidate[0, :, ::-1]
    candidate[20:22] = original[3:5]
    candidate[22] = candidate[1, 2]
    candidate[23] = prob * original[0].astype(float) + (1 - prob) * candidate[1].astype(
        float
    )
    return candidate


def report():
    base = before.read(9624)
    rows = [m.read(n) for n in (9629, 9630)]
    scores = np.stack(
        [
            assemble(base["scores"][i], row["common"], row["prob"])
            for i, row in enumerate(rows)
        ]
    )
    return {
        "run": 9631,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9624, 9629, 9630)],
        "arms": m.ARMS,
        "layout": "Same routes as R9624. Only use the signed source component if relevance is at least one half. Ties turn off all writes. Scores indexed by model, arm, explanation, signed source, context and item. No answer labels.",
    }, {"scores": scores}


if __name__ == "__main__":
    m.io.save(m.file(9631, "policy"), *report())
