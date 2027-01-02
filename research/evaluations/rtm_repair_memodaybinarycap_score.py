"""R9548. Sharp common binary gate ceiling at fixed source confidence."""

import numpy as np
import rtm_repair_memodaybinarycap_paths as m
from rtm_repair_memodaytwinnative_score import left_ticks


def outcomes(answers, labels, ticks, truth):
    if (
        answers.dtype != np.bool_
        or answers.shape != (2, 2, 9, 16, 16)
        or labels.shape != (16, 16, 2)
        or ticks.shape != (2, *truth.shape)
        or truth.shape[1:] != (2, 32)
        or not np.isin(ticks, np.arange(9)).all()
        or not np.isin(truth, (-1, 1)).all()
    ):
        raise ValueError("Unexpected answer or site layout")
    # Count the observed number of uses of each (context, side, tick).
    freq = np.zeros((2, 9, 16, 2), np.int64)
    for regime, site in np.ndindex(2, 32):
        np.add.at(
            freq[regime, :, site % 16],
            (ticks[regime, ..., site], (truth[..., site] < 0).astype(int)),
            1,
        )
    diff = answers[:, 0] != answers[:, 1]
    correct = answers[:, 0, ..., None] == labels

    def total(mask):
        return np.einsum("mrcij,arcj->ma", mask & diff[..., None], freq)

    return total(correct), total(~correct)


def report():
    predictions = m.read(9547)["opened"]
    values = []
    for j, (source, n) in enumerate(((m.e, 9518), (m.w, 9540))):
        bank = source.read(n + 1)
        labels = m.e.focus.labels(source.read(n)["index"]).reshape(16, 16, 2)
        tick = left_ticks(bank["old"], bank["prob"])[0, :, :, :, 1]
        values.append(outcomes(predictions[j], labels, tick, bank["truth"]))
    wins, losses = np.stack(values).transpose(1, 0, 2, 3)
    disagree = (predictions[:, :, 0] != predictions[:, :, 1]).sum((-1, -2))
    return {
        "run": 9548,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9518, 9519, 9540, 9541, 9547)],
        "layout": "Disagreement by panel, backbone and tick. For independent and shared cache DP, W and L count histories times twins times addresses times items. Divide by 1024 for the sharp oracle interval [-L, W] on a 512-answer mean. Not a prediction.",
    }, {
        "disagree": disagree,
        "wins": wins,
        "losses": losses,
        "upper": wins / 1024,
        "excluded": wins < 8192,
    }


if __name__ == "__main__":
    m.io.save(m.file(9548, "score"), *report())
