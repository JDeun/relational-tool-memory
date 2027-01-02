"""R9558. Test an adaptive writer on the new panel without further tuning."""

import numpy as np
import rtm_repair_memodaywriter_data as m
from rtm_repair_memodaytwinnative_score import contrasts, counts, left_ticks


def gates(gain, ci, restored):
    passed = (gain[:, 0, 0] >= 8) & (ci[:, 0, 0, :, 0] > 0) & (gain[:, 0, 1] >= -1)
    return restored & passed[:, 1:3].all(-1), restored & passed[:, 1:].all(-1)


def evaluate(scores, index, bank):
    labels = m.focus.labels(index).reshape(16, 16, 2)
    tick = left_ticks(bank["old"], bank["prob"])
    hits, context, split = counts(scores, labels, tick, bank["old"], bank["truth"])
    restored = (
        all(
            np.array_equal(bank[k][:, :, :, :2], bank[k][:, :, :, 2:])
            for k in ("site", "copy", "reply", "prob")
        )
        and np.array_equal(tick[..., :2, :], tick[..., 2:, :])
        and np.array_equal(hits[..., :2], hits[..., 2:])
    )
    gain, ci = contrasts(context)
    improved, superior = gates(gain, ci, restored)
    return {
        "mean": context.sum(-1).mean(-1),
        "context": context,
        "hits": hits,
        "split": split,
        "gain": gain,
        "ci": ci,
        "tick": tick,
        "restored": np.asarray(restored),
        "improved": improved,
        "superior": superior,
    }


def report():
    return {
        "run": 9558,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9550, 9551, 9557)],
        "arms": m.ARMS,
        "seed": 946101,
        "layout": "R9524 axes. Paired independent DP, shared-error guard, exact restoration. Improvement requires beating both the untrained shift and ablation. Final masks require R9559 checks.",
    }, evaluate(m.read(9557)["scores"], m.read(9550)["index"], m.read(9551))


if __name__ == "__main__":
    m.io.save(m.file(9558, "score"), *report())
