"""R9545. Paired relevance and answer tests on unseen paraphrased questions."""

import numpy as np
import rtm_repair_memodaywordshift_data as m
from rtm_repair_memodayearlygate_verify import capture
from rtm_repair_memodaytwinnative_score import contrasts, counts, left_ticks


def gates(gain, ci, hooks, restored):
    primary = gain[:, 0, 0]
    passed = (primary >= 8) & (ci[:, 0, 0, :, 0] > 0) & (gain[:, 0, 1] >= -1)
    valid = hooks & restored
    return valid & passed[:, 1:3].all(-1), valid & passed[:, 1:].all(-1)


def report():
    bank = m.read(9541)
    policy = m.read(9544)
    labels = m.focus.labels(m.read(9540)["index"]).reshape(16, 16, 2)
    relevant = labels[..., 0] != labels[..., 1]
    accuracy = (policy["use"] == relevant).mean((-1, -2))
    tick = left_ticks(bank["old"], bank["prob"])
    hits, context, split = counts(
        policy["scores"], labels, tick, bank["old"], bank["truth"]
    )
    restored = (
        all(
            np.array_equal(bank[k][:, :, :, :2], bank[k][:, :, :, 2:])
            for k in ("site", "copy", "reply", "prob")
        )
        and np.array_equal(tick[..., :2, :], tick[..., 2:, :])
        and np.array_equal(hits[..., :2], hits[..., 2:])
    )
    hooks = np.array(
        [capture(m.read(9542 + i), width) for i, width in enumerate((1024, 1536))]
    )
    gain, ci = contrasts(context)
    improved, superior = gates(gain, ci, hooks, restored)
    return {
        "run": 9545,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in range(9540, 9545)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Independent and shared cache errors, R9524 paired contrasts. Relevance accuracy by model and first five paths. Improvement against both preceding internal selectors.",
    }, {
        "tick": tick,
        "hits": hits,
        "context": context,
        "split": split,
        "mean": context.sum(-1).mean(-1),
        "restored": np.asarray(restored),
        "accuracy": accuracy,
        "gain": gain,
        "ci": ci,
        "improved": improved,
        "superior": superior,
    }


if __name__ == "__main__":
    m.io.save(m.file(9545, "score"), *report())
