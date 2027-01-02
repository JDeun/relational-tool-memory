"""R9699. Score the sealed radius comparisons on paired stale responses."""

import numpy as np
import rtm_repair_memodayfocuspair_data as focus
import rtm_repair_memodayhinge_data as m
from rtm_repair_memodaytwinnative_score import contrasts


def contexts(scores, indices, prior, truth, labels):
    """Summarize 512 answers per world, preserving history and context pairing."""
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 15, 3, 3, 16, 16)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected FP32 margins, signed worlds and binary labels")
    for route in (indices, prior):
        if (
            route.shape != (n, 3, 2, 4, 32)
            or route.dtype != np.uint8
            or (route > 8).any()
        ):
            raise ValueError("Expected nine valid bank and source combinations")
        if not np.array_equal(route[..., :2, :], route[..., 2:, :]):
            raise ValueError("Failed to restore the clean or stale route")

    context = np.empty((2, 3, 15, n, 16))
    groups = np.empty((2, 3, 15, 2))
    ctx = np.arange(32) % 16
    side = (truth[:, None] < 0).astype(np.intp)
    varying = labels[..., 0] != labels[..., 1]
    for model, arm in np.ndindex(2, 15):
        # The past-only comparison has its own sealed routing indices.
        code = (prior if arm == 11 else indices)[..., 1, :]
        answer = scores[model, arm].reshape(9, 16, 16, 1) > 0
        correct = answer == labels
        table = np.stack(
            [
                (correct & mask[..., None]).sum(-2, dtype=np.int8)
                for mask in (~varying, varying)
            ],
            axis=-1,
        )
        selected = table[code, ctx, side]
        groups[model, :, arm] = selected.sum(-2).mean((0, 2))
        counts = selected.sum(-1).reshape(n, 3, 2, 2, 16)
        context[model, :, arm] = counts.sum(-2).mean(-2).transpose(1, 0, 2)
    return context, groups


def masks(gain, ci):
    if (
        gain.shape != (2, 3, 15)
        or ci.shape != (*gain.shape, 2)
        or not np.isfinite(gain).all()
        or not np.isfinite(ci).all()
        or (ci[..., 0] > ci[..., 1]).any()
    ):
        raise ValueError("Invalid gains or paired intervals")
    retained = (gain[:, :, 1] >= -1).all(1)
    improved = retained & (gain[:, 1, 1] >= 1) & (ci[:, 1, 1, 0] > 0)
    internal = (
        (gain[:, 0, 2:8] >= 8).all(1)
        & (ci[:, 0, 2:8, 0] > 0).all(1)
        & (gain[:, 1:, 2:8] >= -1).all((1, 2))
    )
    return {"retained": retained, "improved": improved, "internal": internal}


def evaluate(scores, indices, prior, truth, labels):
    context, groups = contexts(scores, indices, prior, truth, labels)
    mean = context.sum(-1).mean(-1)
    np.testing.assert_allclose(groups.sum(-1), mean, atol=1e-12, rtol=0)
    gain, ci = contrasts(context)
    return {
        "context": context,
        "mean": mean,
        "gain": gain,
        "ci": ci,
        "groups": groups,
        "restored": np.asarray(True),
        **masks(gain, ci),
    }


def report():
    panel, bank, seal = map(m.read, (9693, 9694, 9698))
    labels = focus.labels(panel["index"]).reshape(16, 16, 2)
    return m.meta(
        9699,
        [9693, 9694, 9698],
        "Model, copy rate, arm. Paired stale gains are merged minus comparator. "
        "Groups give mean correct per 512 on stable and varying labels. "
        "Restoration checks clean/repair and stale/rollback routes before scoring.",
        seed=946101,
        arms=m.ARMS,
    ), evaluate(seal["scores"], seal["indices"], seal["prior"], bank["truth"], labels)


if __name__ == "__main__":
    m.io.save(m.file(9699, "score"), *report())
