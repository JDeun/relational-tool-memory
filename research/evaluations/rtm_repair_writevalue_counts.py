"""R7236. Replay each inspection branch by direct ticket-level indexing."""

import numpy as np
from rtm_repair_gainpair_counts import _mass, _path


def recount(index, bank, grid, state, mode, mass):
    """Return static and routed accuracies by group, plus global mode shares."""
    index, bank, grid, mode = map(np.asarray, (index, bank, grid, mode))
    if (
        index.shape != (128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[:, 0], range(8)).all()
        or not np.isin(index[:, 1:], (0, 1)).all()
    ):
        raise ValueError("Invalid operation, language or side")
    group, lang, side = index.astype(np.int64).T
    slot = 2 * group + lang
    if (np.bincount(slot, minlength=16) != 8).any():
        raise ValueError("Expected eight requests per operation and language")
    for arr, n in ((bank, 68), (grid, 81)):
        if (
            arr.shape != (2, 4, n, 128)
            or arr.dtype.kind not in "iuf"
            or not np.isin(arr, (-1, 0, 1)).all()
        ):
            raise ValueError("Invalid reader bank")
    if not np.array_equal(grid[:, :, 0], bank[:, :, 13]):
        raise ValueError("Mismatched bypass")
    if (
        mode.shape != (4, 2, 17, 4, 2, 2, 2, 128)
        or mode.dtype.kind not in "iu"
        or not np.isin(mode, range(3)).all()
    ):
        raise ValueError("Invalid ticket modes")

    # Integrate c jointly with the calibration outcome. Keep all 544 paths
    # in K, world, variant, first error, second error order through routing.
    paired = np.array([[[16 + j, 4 - j], [4 - j, 1 + j]] for j in range(5)])
    weights = np.einsum(
        "ck,cbt,w,v->kwvbt", _mass(mass)[0], paired, [7, 1, 1, 1], [1, 1]
    ).ravel() / (5 * 25 * 10 * 2)
    rows = np.argsort(slot)
    final = _path(state, 4).reshape(-1, 16)[:, slot[rows]]
    modes = mode.reshape(4, 2, -1, 128)[..., rows]
    points = 1 + np.concatenate((bank, grid), axis=2).astype(np.int8) * (
        1 - 2 * side.astype(np.int8)
    )
    ticket = points.transpose(0, 1, 3, 2)
    j = np.arange(81)
    readers = np.stack(
        (
            np.r_[13, np.full(81, 68)],
            np.r_[45, 68 + 9 * (j // 9)],
            np.r_[46, 68 + j],
        )
    )
    # Gather the selected scores directly on every path. This preserves
    # within-slot variation and the shared dependence of state and mode.
    static = np.empty((8, 2, 149))
    routed = np.empty((8, 4, 2, 82))
    share = np.empty((4, 2, 3))
    for model in range(2):
        scores = ticket[model, final, rows]
        grouped = scores.reshape(-1, 8, 16, 149).sum(2, dtype=np.int16)
        static[:, model] = np.einsum("k,kgr->gr", weights, grouped) / 32
        table = ticket[model][:, :, readers].transpose(0, 2, 1, 3)
        for policy in range(4):
            branch = modes[policy, model]
            selected = table[final, branch, rows]
            sums = selected.reshape(-1, 8, 16, 82).sum(2, dtype=np.int16)
            routed[:, policy, model] = np.einsum("k,kgr->gr", weights, sums) / 32
            for m in range(3):
                share[policy, model, m] = weights @ (branch == m).sum(1) / 128
    return static, routed, share
