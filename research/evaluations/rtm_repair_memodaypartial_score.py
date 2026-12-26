"""R9654. Use the sealed bank-only reset on all matched readers."""

import numpy as np
import rtm_repair_memodaypartial_data as m
from rtm_repair_memodaypartial_exact import benchmark
from rtm_repair_memodaytwinnative_score import contrasts

ARMS = (*m.ARMS, *("split_" + k for k in m.RULES[1:]))


def contexts(scores, indices, truth, labels):
    n = len(truth)
    if (
        scores.shape != (2, 24, 3, 3, 16, 16)
        or not np.isfinite(scores).all()
        or indices.shape != (6, n, 3, 2, 4, 32)
        or indices.dtype != np.uint8
        or indices.max() > 8
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Unknown model, route or target")
    if not np.array_equal(indices[..., :2, :], indices[..., 2:, :]):
        raise ValueError("Correction or rollback failed")
    ctx = np.arange(32) % 16
    side = (truth[:, None] < 0).astype(np.intp)
    context = np.empty((2, 3, len(ARMS), n, 16))
    totals = np.empty((2, 3, len(ARMS), 2))
    stable = labels[..., 0] == labels[..., 1]
    for i, j in np.ndindex(2, len(ARMS)):
        rule = j - 23 if j >= 24 else 3 if j == 12 else 0
        arm = j if j < 24 else 0
        key = indices[rule, ..., 1, :]
        ok = (scores[i, arm].reshape(9, 16, 16, 1) > 0) == labels
        hits = ok.sum(-2, dtype=np.int8)[key, ctx, side]
        same = (ok[..., 0] & stable).sum(-1, dtype=np.int8)[key, ctx]
        context[i, :, j] = (
            hits.reshape(n, 3, 2, 2, 16).sum(-2).mean(-2).transpose(1, 0, 2)
        )
        totals[i, :, j] = np.stack(
            [v.sum(-1).mean((0, 2)) for v in (same, hits - same)], axis=-1
        )
    return context, totals


def masks(gain, ci):
    if (
        gain.shape != (2, 3, 29)
        or ci.shape != (*gain.shape, 2)
        or not np.isfinite(gain).all()
        or not np.isfinite(ci).all()
        or (ci[..., 0] > ci[..., 1]).any()
    ):
        raise ValueError("Invalid paired comparisons")
    win = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1:] >= -1).all(1)
    improvement = (
        (gain[:, 1, 24] >= 1)
        & (ci[:, 1, 24, 0] > 0)
        & (gain[:, (0, 2), 24] >= -1).all(-1)
    )
    return {
        "better": improvement,
        "direct": win[:, 3:8].all(1),
        "internal": win[:, [2, 3, 4, 5, 6, 7, 14]].all(1),
        "superior": win[:, 1:].all(1),
    }


def calibration(bank, policy):
    truth = bank["truth"][:, None] != bank["old"][:, None, None, :]
    p = np.stack((bank["prob"][..., 1, 4, :], policy["p"][..., 1, :]))
    hit = np.where(p == 0.5, 0.5, (p > 0.5) == truth)
    return {
        "sourceHits": hit.sum(-1).mean((1, 3)).T,
        "brier": ((p - truth) ** 2).sum(-1).mean((1, 3)).T,
        "changed": np.count_nonzero(
            np.sign(p[0] - 0.5) != np.sign(p[1] - 0.5), axis=-1
        ).mean((0, 2)),
        "split": policy["diverse"][..., 1].mean((0, 2)),
    }


def report():
    panel, bank, policy, seal = map(m.read, (9648, 9649, 9650, 9653))
    labels = m.prev.focus.labels(panel["index"]).reshape(16, 16, 2)
    context, groups = contexts(seal["scores"], seal["indices"], bank["truth"], labels)
    gain, ci = contrasts(context)
    out = {
        "context": context,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "groups": groups,
        "restored": np.asarray(True),
        **masks(gain, ci),
        **calibration(bank, policy),
    }
    out.update({"exact_" + k: v for k, v in benchmark().items()})
    return m.meta(
        9654,
        [9648, 9649, 9650, 9653],
        "Model by copy rate by arm, bank-only minus comparator. Groups split stable/changed answers. Source diagnostics sum over 32 sites, ties get half credit. Independent, joint, and (theory only) known replication probability.",
        arms=ARMS,
        seed=946101,
    ), out


if __name__ == "__main__":
    m.io.save(m.file(9654, "score"), *report())
