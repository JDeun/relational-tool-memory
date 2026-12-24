"""R9755. Join the sealed Dory margins to the paired stale worlds."""

import numpy as np

SEED = 946101


def labels(index):
    """Decode the two report bits for each question and language, as in R9267."""
    if (
        index.shape != (32, 4, 2)
        or index.dtype.kind not in "iu"
        or not np.isin(index, range(4)).all()
    ):
        raise ValueError("Expected four report pairs for each of 32 questions")
    facts = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    question = np.arange(32) // 2 % 2
    return facts[index, question[:, None, None]].reshape(8, 16, 2)


def contrasts(context):
    """R9461 paired bootstrap with eight contexts, sampled after histories."""
    rng = np.random.default_rng(SEED)
    n = context.shape[-2]
    delta = context[:, :, :1] - context
    gain = delta.sum(-1).mean(-1)
    counts = np.empty((4096, n), np.int32)
    for row in counts:
        row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
    chosen = rng.integers(8, size=(4096, 8))
    flat = np.moveaxis(delta, -2, 0).reshape(n, -1)
    draws = np.empty((4096, *gain.shape))
    for start in range(0, 4096, 128):
        batch = slice(start, start + 128)
        subtotal = (counts[batch] @ flat).reshape(128, -1, 8)
        draws[batch] = (
            np.take_along_axis(subtotal, chosen[batch, None, :], axis=2)
            .sum(-1)
            .reshape(128, *gain.shape)
            / n
        )
    ci = np.moveaxis(np.quantile(draws, (0.025, 0.975), axis=0), 0, -1)
    return gain, ci


def counts(seal, truth, target):
    n = len(truth)
    grid, side, past = (seal[k] for k in ("grid", "side", "past"))
    if (
        not n
        or grid.shape != (2, 9, 8, 16, 2)
        or grid.dtype != np.float32
        or not np.isfinite(grid).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or target.shape != (8, 16, 2)
        or not np.isin(target, (0, 1)).all()
    ):
        raise ValueError("Invalid Dory margins or twin labels")
    for route in (side, past):
        if (
            route.shape != (n, 3, 2, 4, 32)
            or route.dtype != np.uint8
            or (route > 1).any()
        ):
            raise ValueError("Expected binary report selections in all four phases")
    restored = all(np.array_equal(v[..., :2, :], v[..., 2:, :]) for v in (side, past))
    ctx = np.arange(32) % 8
    actual = (truth[:, None, :, None, :] < 0).astype(np.intp)
    # Subgroup order is English stable/varying, then Korean stable/varying.
    group = 2 * (np.arange(16) // 4 % 2) + (target[..., 0] != target[..., 1])
    masks = group[..., None, None, None] == np.arange(4)
    context = np.empty((2, 3, 9, n, 8))
    phase = np.empty((2, 3, 9, 4))
    breakdown = np.empty((2, 3, 9, 2, 2))
    for i, arm in np.ndindex(2, 9):
        # The reverse grid is already reversed. Only past takes another route.
        route = past if arm == 6 else side
        right = (grid[i, arm, ..., None] > 0) == target[..., None, :]
        table = (right[..., None] & masks).sum(1, dtype=np.int8)
        hits = table.sum(-1, dtype=np.int8)[ctx, route, actual]
        restored = restored and np.array_equal(hits[..., :2, :], hits[..., 2:, :])
        phase[i, :, arm] = hits.sum(-1).mean((0, 2))
        stale = hits[..., 1, :].reshape(n, 3, 2, 4, 8)
        context[i, :, arm] = stale.sum(-2).mean(-2).transpose(1, 0, 2)
        selected = table[ctx, route[..., 1, :], actual[..., 0, :]]
        breakdown[i, :, arm] = selected.sum(-2).mean((0, 2)).reshape(3, 2, 2)
    return context, phase, breakdown, np.asarray(restored)


def evaluate(seal, truth, target):
    context, phase, breakdown, restored = counts(seal, truth, target)
    mean = context.sum(-1).mean(-1)
    np.testing.assert_allclose(mean, phase[..., 1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(mean, breakdown.sum((-1, -2)), rtol=0, atol=1e-12)
    gain, ci = contrasts(context)
    wins = (gain[:, 0] >= 8) & (ci[:, 0, :, 0] > 0) & (gain[:, 1:] >= -1).all(1)
    return {
        "context": context,
        "mean": mean,
        "gain": gain,
        "ci": ci,
        "groups": breakdown.sum(-2),
        "language": breakdown.sum(-1),
        "phase": phase,
        "restored": restored,
        "internal": restored & wins[:, 1:5].all(1),
    }


def report():
    import rtm_repair_memodaydory_data as m

    panel, bank, seal = map(m.read, (9749, 9750, 9754))
    return m.meta(
        9755,
        [9749, 9750, 9754],
        "Axes are loop count (1,2), copy rate (0,1/2,1), arm. Mean stale hits per "
        "512 average both twins. Gain and 95% CI are RTM minus each comparator. "
        "Context retains history and eight situations. Groups split invariant and "
        "varying targets, language splits English and Korean. Phase gives clean, "
        "stale, repaired and rolled-back hits. Restored checks routes and counts. "
        "Internal requires all four comparisons with base, direct X/Z and post.",
        seed=SEED,
        arms=m.ARMS,
    ), evaluate(seal, bank["truth"], labels(panel["index"]))


if __name__ == "__main__":
    import rtm_repair_memodaydory_data as m

    m.io.save(m.file(9755, "score"), *report())
