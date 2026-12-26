"""R9538. A paired diagnostic on the same panels, not independent replication."""

import numpy as np
import rtm_repair_memodayclausegate_data as m
import rtm_repair_memodaytailgate_fit as gate
from rtm_repair_memodaygradegate_score import gates
from rtm_repair_memodaytwinnative_score import contrasts, counts, left_ticks


def report():
    policy = m.read(9537)
    old, new = gate.read(9498), m.e.read(9523)
    labels = np.stack(
        [
            m.e.focus.labels(r["index"]).reshape(16, 16, 2)
            for r in (m.previous.read(9482), m.e.read(9518))
        ]
    )
    truth = labels[..., 0] != labels[..., 1]
    original = np.stack([old["margin"], new["margin"]]) > 0
    accuracy = np.stack(
        [(x == truth[:, None]).mean((-1, -2)) for x in (original, policy["use"])],
        axis=-1,
    )
    better = (accuracy[..., 1] > accuracy[..., 0]).all(0) & (accuracy[1, :, 1] >= 0.7)
    bank = m.e.read(9519)
    tick = left_ticks(bank["old"], bank["prob"])
    hits, context, split = counts(
        policy["scores"], labels[1], tick, bank["old"], bank["truth"]
    )
    baseline = m.e.read(9524)
    np.testing.assert_array_equal(hits[:, :, :, 1], baseline["hits"][:, :, :, 0])
    restored = baseline["restored"] & np.array_equal(hits[..., :2], hits[..., 2:])
    gain, ci = contrasts(context)
    improved, superior = gates(gain, ci, m.e.read(9525)["hooks"] & better, restored)
    return {
        "run": 9538,
        "registration": m.REG,
        "sources": [
            m.PINS[n] for n in (9482, 9498, 9518, 9519, 9523, 9524, 9525, 9537)
        ],
        "seed": 946101,
        "arms": m.ARMS,
        "layout": "Accuracy by panel, model, original/augmented detector. Paired new-panel answers and adoption masks. Uses the same held-out questions as R9524.",
    }, {
        "accuracy": accuracy,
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
    m.io.save(m.file(9538, "score"), *report())
