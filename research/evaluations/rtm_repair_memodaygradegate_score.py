"""R9530. Compare graded and hard relevance decisions before ledger transfer."""

import numpy as np
import rtm_repair_memodayearlygate_data as e
import rtm_repair_memodaygradegate_measure as m
from rtm_repair_memodaytwinnative_score import contrasts, counts, left_ticks


def gates(gain, ci, hooks, restored):
    passed = (gain[:, 0, 0] >= 8) & (ci[:, 0, 0, :, 0] > 0) & (gain[:, 0, 1] >= -1)
    valid = hooks & restored
    return valid & passed[:, 1], valid & passed[:, 1:].all(-1)


def report():
    bank = e.read(9519)
    tick = left_ticks(bank["old"], bank["prob"])
    labels = e.focus.labels(e.read(9518)["index"]).reshape(16, 16, 2)
    hits, context, split = counts(
        m.read(9529)["scores"], labels, tick, bank["old"], bank["truth"]
    )
    baseline = e.read(9524)
    np.testing.assert_array_equal(hits[:, :, :, 1], baseline["hits"][:, :, :, 0])
    np.testing.assert_array_equal(tick, baseline["tick"])
    restored = baseline["restored"] & np.array_equal(hits[..., :2], hits[..., 2:])
    gain, ci = contrasts(context)
    improved, superior = gates(gain, ci, e.read(9525)["hooks"], restored)
    return {
        "run": 9530,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9518, 9519, 9524, 9525, 9529)],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Same R9524 axes and paired draws. Gated improvement requires superiority over the previous binary selector and shared-error protection.",
    }, {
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


if __name__ == "__main__":
    m.io.save(m.file(9530, "score"), *report())
