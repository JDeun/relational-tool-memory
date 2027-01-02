"""R9671. Compare eight-query policies with counterfactual answers fixed."""

import numpy as np
import rtm_repair_memodaycopyplan_data as m
import rtm_repair_memodaytrustscale_data as prior
from rtm_repair_memodaytwinnative_score import contrasts


def evaluate(scores, decision, truth, labels):
    n = len(truth)
    if (
        scores.shape != (2, 7, 3, 9, 16, 16)
        or not np.isfinite(scores).all()
        or decision.shape != (n, 3, 2, 4, 3, 32)
        or decision.dtype != np.uint8
        or decision.max() > 26
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Invalid paired policy inputs")
    if not np.array_equal(decision[:, :, :, :2], decision[:, :, :, 2:]):
        raise ValueError("Policy not restored")
    side = (truth[:, None, :, None] < 0).astype(np.intp)
    indices = decision[:, :, :, 1]
    ctx = np.arange(32) % 16
    context = np.empty((2, 3, 3, 7, n, 16))
    for i, k in np.ndindex(2, 7):
        grid = scores[i, k].reshape(27, 16, 16, 1)
        table = ((grid > 0) == labels).sum(-2)
        hits = table[indices, ctx, side]
        context[i, :, :, k] = (
            (hits[..., :16] + hits[..., 16:]).mean(2).transpose(1, 2, 0, 3)
        )
    return context


def comparisons(values):
    pooled = np.concatenate((values[:, :, :, 2], values[:, :, :, :2, 0]), axis=3)
    return contrasts(pooled)


def report():
    bank, policy = m.read(9669), m.read(9670)
    seal = prior.read(9662)
    parts = []
    for i, panel in enumerate((prior.prev.read(9648), prior.read(9658))):
        labels = prior.prev.prev.focus.labels(panel["index"]).reshape(16, 16, 2)
        parts.append(
            evaluate(seal["scores"][i], policy["indices"], bank["truth"], labels)
        )
    values = np.stack(parts)
    gain, ci = comparisons(values)
    delta = (
        (gain[:, :, 1, 7] >= 1)
        & (ci[:, :, 1, 7, 0] > 0)
        & (gain[:, :, 0, 7] >= -1)
        & (gain[:, :, 2, 7] >= -1)
    )
    win = (gain[:, :, 0] >= 8) & (ci[:, :, 0, :, 0] > 0) & (gain[:, :, 1:] >= -1).all(2)
    flip = bank["old"][:, None, None, None, :] != bank["truth"][:, None, :, None, :]
    p = bank["prob"][:, :, :, 1]
    metrics = np.stack(
        [
            v.sum(-1).mean((0, 2)).T
            for v in (np.where(p == 0.5, 0.5, (p > 0.5) == flip), (p - flip) ** 2)
        ],
        -1,
    )
    ns = bank["ns"][:, :, :, 1]
    return m.meta(
        9671,
        [9648, 9658, 9662, 9668, 9669, 9670],
        "Language panel, backbone, copy probability, policy, reader. Gains compare Brier-optimal internal to own matched six controls then previous and hit-optimal internal. Source metrics per policy and copy probability. Wall and CPU microseconds at stale phase by policy.",
        policies=m.PLANS,
        arms=(*prior.ARMS[:7], "previous", "hitOptimal"),
        seed=946101,
    ), {
        "context": values,
        "mean": values.mean(-2).sum(-1),
        "gain": gain,
        "ci": ci,
        "metrics": metrics,
        "improves": delta,
        "internal": win[:, :, 1:7].all(-1),
        "restored": np.asarray(True),
        "us": np.quantile(ns, [0.5, 0.95], axis=(0, 1, 2)) / 1000,
    }


if __name__ == "__main__":
    m.io.save(m.file(9671, "score"), *report())
