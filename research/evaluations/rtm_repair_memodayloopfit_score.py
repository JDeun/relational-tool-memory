"""R9745. Compute incremental, feedback-specific and internal gains."""

import numpy as np
import rtm_repair_memodayfocuspair_data as focus
import rtm_repair_memodayloopfit_data as m
from rtm_repair_memodayhinge_score import contexts
from rtm_repair_memodaytwinnative_score import contrasts


def decisions(gain, ci):
    if (
        gain.shape != (2, 3, 18)
        or ci.shape != (2, 3, 18, 2)
        or not np.isfinite(gain).all()
        or not np.isfinite(ci).all()
        or (ci[..., 0] > ci[..., 1]).any()
    ):
        raise ValueError("Invalid paired gains")
    good = ((gain[:, :2] >= 1) & (ci[:, :2, :, 0] > 0)).all(1) & (gain[:, 2] >= -1)
    win = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1:].min(1) >= -1)
    return {
        "better": good[:, 6],
        "feedback": good[:, [1, 6, 9, 14]].all(1),
        "internal": win[:, [2, 3, 4, 5, 7, 12, 13, 15, 16, 17]].all(1),
    }


def evaluate(seal, truth, labels):
    args = (seal["indices"], seal["prior"], truth, labels)
    primary = contexts(seal["scores"][:, :15], *args)
    extra = contexts(seal["scores"][:, np.arange(15) % 3 + 15], *args)
    context, groups = [
        np.concatenate((a, b[:, :, :3]), axis=2)
        for a, b in zip(primary, extra, strict=True)
    ]
    mean = context.sum(-1).mean(-1)
    np.testing.assert_array_equal(mean, groups.sum(-1))
    gain, ci = contrasts(context)
    return {
        "context": context,
        "mean": mean,
        "groups": groups,
        "gain": gain,
        "ci": ci,
        **decisions(gain, ci),
    }


def report():
    panel, bank, seal = map(m.read, (9737, 9738, 9744))
    labels = focus.labels(panel["index"]).reshape(16, 16, 2)
    return m.meta(
        9745,
        [9737, 9738, 9744],
        "Positive is three-step minus comparator. Axes are model, copy rate, reader. Groups separate invariant and varying answers.",
        arms=m.ARMS,
        seed=946101,
    ), evaluate(seal, bank["truth"], labels)


if __name__ == "__main__":
    m.io.save(m.file(9745, "score"), *report())
