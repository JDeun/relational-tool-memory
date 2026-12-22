"""R8062. Keep each identical northern input pair together for quantity training."""

import numpy as np


def _inputs(d):
    # Slice each column before transforming it. No southern row participates in
    # grouping, even when this is called with the unsplit R8041 archive.
    if "site" in d and not (d["site"][:64] == "north").all():
        raise ValueError("Expected the northern training rows first")
    if "keys" in d:
        keys = d["keys"][:64]
        if keys.shape != (64, 5):
            raise ValueError("Expected five public receipt columns")
        bits = keys.T
    else:
        bits = [d[k][:64] for k in ("past", "current", "probe", "reliability")]
    return list(zip(d["transport"][:64], d["preferred"][:64], *bits, strict=True))


def regroup(d):
    """Return a copy of the 64-step schedule with only quantity rows reordered."""
    steps, task = d["steps"], d["task"]
    if (
        steps.shape != (64, 8)
        or steps.dtype.kind not in "iu"
        or task.shape != (64,)
        or not np.isin(task, (0, 1)).all()
    ):
        raise ValueError("Expected 64 minibatches of eight for two tasks")
    inputs = _inputs(d)
    result = steps.copy()
    for start in range(0, 64, 16):
        cycle = np.arange(start, start + 16)
        quantity = cycle[task[cycle] == 1]
        for rows in (quantity, cycle[task[cycle] == 0]):
            if not np.array_equal(np.sort(steps[rows].ravel()), np.arange(64)):
                raise ValueError("Expected every training row once per task and epoch")

        # Dict insertion order preserves the first encounter of each input.
        groups = {}
        for i in steps[quantity].ravel():
            groups.setdefault(inputs[i], []).append(i)
        pairs = [rows for rows in groups.values() if len(rows) == 2]
        singles = [rows[0] for rows in groups.values() if len(rows) == 1]
        if len(pairs) != 16 or len(singles) != 32:
            raise ValueError("Expected sixteen input pairs and thirty-two singletons")
        result[quantity, :4] = np.reshape(pairs, (8, 4))
        result[quantity, 4:] = np.reshape(singles, (8, 4))
    return result
