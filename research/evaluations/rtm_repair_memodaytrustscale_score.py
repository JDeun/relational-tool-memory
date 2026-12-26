"""R9663. Test adaptive versus fixed strengths on two separately scored panels."""

import numpy as np
import rtm_repair_memodaytrustscale_data as m
from rtm_repair_memodaytwinnative_score import contrasts


def evaluate(scores, indices, truth, labels):
    n = len(truth)
    if (
        scores.shape != (2, 7, 3, 9, 16, 16)
        or not np.isfinite(scores).all()
        or indices.shape != (6, n, 3, 2, 4, 32)
        or indices.dtype != np.uint8
        or indices.max() > 26
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected six aligned trust policies")
    if not np.array_equal(indices[..., :2, :], indices[..., 2:, :]):
        raise ValueError("Correction or rollback failed")
    side = (truth[:, None] < 0).astype(np.intp)
    ctx = np.arange(32) % 16
    context = np.empty((2, 3, 12, n, 16))
    groups = np.empty((2, 3, 12, 2))
    stable = labels[..., 0] == labels[..., 1]
    for i, j in np.ndindex(2, 12):
        grid = scores[i, j if j < 7 else 0].reshape(27, 16, 16)
        key = indices[max(0, j - 6), ..., 1, :]
        correct = (grid[..., None] > 0) == labels
        same = (correct[..., 0] & stable).sum(-1)[key, ctx]
        hits = correct.sum(-2)[key, ctx, side]
        context[i, :, j] = (hits[..., :16] + hits[..., 16:]).mean(2).transpose(1, 0, 2)
        groups[i, :, j] = np.stack(
            [z.sum(-1).mean((0, 2)) for z in (same, hits - same)], axis=-1
        )
    return context, groups


def masks(gain, ci):
    if (
        gain.shape != (2, 2, 3, 12)
        or ci.shape != (*gain.shape, 2)
        or not np.isfinite(gain).all()
        or not np.isfinite(ci).all()
        or (ci[..., 0] > ci[..., 1]).any()
    ):
        raise ValueError("Invalid paired intervals")
    improves = (
        (gain[:, :, 1] >= 1)
        & (ci[:, :, 1, :, 0] > 0)
        & (gain[:, :, 0] >= -1)
        & (gain[:, :, 2] >= -1)
    )
    better = (
        (gain[:, :, 0] >= 8) & (ci[:, :, 0, :, 0] > 0) & (gain[:, :, 1:] >= -1).all(2)
    )
    return {
        "beatsFixed": improves[:, :, 7:9].all(-1),
        "benefitsFromMix": improves[:, :, 9],
        "direct": better[:, :, 1:6].all(-1),
        "internal": better[:, :, 1:7].all(-1),
    }


def report():
    seal = m.read(9662)
    truth = m.prev.read(9649)["truth"]
    batches = []
    for i, panel in enumerate((m.prev.read(9648), m.read(9658))):
        labels = m.prev.prev.focus.labels(panel["index"]).reshape(16, 16, 2)
        batches.append(evaluate(seal["scores"][i], seal["indices"], truth, labels))
    context, groups = map(np.stack, zip(*batches, strict=True))
    gain, ci = contrasts(context)
    steps = seal["indices"][0, ..., 1, :] % 9
    distribution = np.stack([(steps == j).sum((0, 2, 3)) for j in range(9)], -1)
    return m.meta(
        9663,
        [9648, 9649, 9658, 9662],
        "Panel, model, replication probability, arm. Paired differences versus adaptive internal read. Same histories across language panels. Counts per tick include twins.",
        seed=946101,
        arms=m.ARMS,
    ), {
        "context": context,
        "groups": groups,
        "mean": context.sum(-1).mean(-1),
        "gain": gain,
        "ci": ci,
        "steps": distribution,
        "restored": np.asarray(True),
        **masks(gain, ci),
    }


if __name__ == "__main__":
    m.io.save(m.file(9663, "score"), *report())
