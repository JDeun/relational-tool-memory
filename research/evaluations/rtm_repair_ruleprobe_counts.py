"""R7344. Recount votes independently across receipt and probe errors."""

import numpy as np

_EPS = 1e-12


def _decisions(groups, passed):
    # The full view and each omission separately select the best fixed gain
    # across the retained operations and all four archive-quality settings.
    retained = [np.arange(8)] + [np.delete(np.arange(8), i) for i in range(8)]
    by_tool = groups.mean(1)
    views = np.stack([by_tool[:, keep].mean(1) for keep in retained], axis=1)
    grid = views[..., 6:249].reshape(2, 9, 3, 81).max(-1)
    controls = np.concatenate((views[..., :3], grid, views[..., 249:]), axis=2)
    gaps = views[..., 5:6] - controls
    bars = np.array([0.03] + [0.01] * 7)
    internal = (
        (gaps[:, 0] >= bars - _EPS) & (gaps[:, 1:] > _EPS).all(1) & passed[:, None]
    )

    advantage = views[..., 5:6] - views[..., 3:5]
    by_quality = groups.mean(2)
    worst = (by_quality[..., 5:6] - by_quality[..., 3:5]).min(1)
    trust = (
        (advantage[:, 0] >= 0.01 - _EPS)
        & (advantage[:, 1:] > _EPS).all(1)
        & (worst >= -0.01 - _EPS)
        & passed[:, None]
    )
    return {"trust": trust, "gaps": gaps, "internal": internal}


def reduce_votes(index, raw, passed):
    """Average query credits under the four registered environments."""
    index, raw, passed = map(np.asarray, (index, raw, passed))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.array_equal(np.sort(index[:, 0]), np.repeat(np.arange(8), 16))
        or not np.isin(index[:, 1:], (0, 1)).all()
        or raw.shape != (2, 4, 2, 128, 251)
        or not np.isin(raw, (-1, 0, 1)).all()
        or passed.shape != (2,)
        or passed.dtype.kind != "b"
    ):
        raise ValueError("Invalid request index, method votes, or physical checks")
    target = np.where(index[:, 2] == 0, 1, -1)[None, None, None, :, None]
    credit = np.where(raw == 0, 0.5, raw == target)
    correct = credit[:, 0].sum(2)
    # Each of the three corrupted orientations gets equal conditional mass.
    averaged = 0.8 * credit[:, :, 0] + 0.2 * credit[:, :, 1]
    good, damaged = averaged[:, 0], averaged[:, 1:].mean(1)
    groups = np.empty((2, 4, 8, 251))
    for env, p in enumerate((0.25, 0.5, 0.7, 0.95)):
        expected = p * good + (1 - p) * damaged
        for tool in range(8):
            groups[:, env, tool] = expected[:, index[:, 0] == tool].mean(1)
    return {"groups": groups, "correct": correct, **_decisions(groups, passed)}
