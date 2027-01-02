"""R7595. Bound fixed readers by integrating half-point credits for both truths."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memobranch_verify import _vote
from rtm_repair_memorenew_verify import _joint


def decisions(x):
    margin = np.asarray(x["margin"])
    if (
        margin.shape != (2, 32, 2, 2, 2, 2, 2, 7, 3, 9)
        or margin.dtype.kind != "f"
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Unexpected R7584 margin")
    votes = _vote(margin[..., [0, 7]])
    actions = np.empty((2, 2, 32, 8, 2, 2, 5), np.int8)
    for j, (lang, alias, slip) in enumerate(np.ndindex(2, 2, 2)):
        # The requested alias equals the function alias. Keep both printed values.
        row = votes[:, :, lang, alias, alias, slip]
        for a, b in np.ndindex(2, 2):
            target = actions[:, :, :, j, a, b]
            both = row[:, :, a, 0 if a == b else 4]
            target[..., :3] = both.transpose(0, 3, 1, 2)
            target[..., 3] = row[:, :, a, 6, 0].swapaxes(1, 2)
            target[..., 4] = row[:, :, b, 2, 0].swapaxes(1, 2)
    return actions


def bounds(actions):
    if (
        actions.shape != (2, 2, 32, 8, 2, 2, 5)
        or not np.isin(actions, (-1, 0, 1)).all()
    ):
        raise ValueError("Unexpected signed actions")
    joint = _joint().reshape(81, 2, 2, 2)
    # For each public observation, sum credits across the two candidate
    # truths before choosing any action. Ties get one of two half-points.
    counts = np.zeros((81, 2, 2, 2), dtype=np.int64)
    for a, b, truth in np.ndindex(2, 2, 2):
        flags = joint[:, :, a ^ truth, b ^ truth]
        counts[:, a, b, truth] = flags[:, 0] * 3 + flags[:, 1]
    unit = int(2 * counts.sum())
    free = np.asarray(int(2 * counts.max(-1).sum()) / unit)
    votes = actions.reshape(2, 2, 256, 2, 2, 5)
    credit = np.stack([1 + votes, 1 - votes], -1)
    score = np.einsum("habw,mriabkw->hmriabk", counts, credit)
    ceiling = np.empty((2, 2, 2, 2))
    # In eight audit rotations each item contributes seven times. The common
    # action is shared across the panel and has access to counts alone.
    for k, n in enumerate((3, 5)):
        subset = score[..., :n]
        shared = subset.sum((3, 4, 5)).max(-1).sum(0)
        local = subset.max(-1).sum((0, 3, 4, 5))
        ceiling[:, :, k, 0] = shared / (unit * 256)
        ceiling[:, :, k, 1] = local / (unit * 256)
    if (
        (np.diff(ceiling, axis=2) < -1e-12).any()
        or (np.diff(ceiling, axis=3) < -1e-12).any()
        or (ceiling > free + 1e-12).any()
    ):
        raise ArithmeticError("Inconsistent nested upper bounds")
    return {"ceiling": ceiling, "free": free}


def verify(x, z, y):
    actions = decisions(x)
    _check({"actions": z["actions"]}, {"actions": actions})
    result = bounds(actions)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memorange_policy as p
    import rtm_repair_memosigned_policy as prior

    x = p.io.load(prior.DEST, p.PINS[7584])
    z = p.io.load(p.DEST, p.PINS[7593])
    y = p.io.load(p.file(7594, "score"), p.PINS[7594])
    return {
        "run": 7595,
        "registration": p.REG,
        "sources": [p.PINS[i] for i in (7584, 7593, 7594)],
        "layout": "Rebuild the five signed actions from both R7584 readings. Integrate both truths before optimizing one shared action or the best available vote for each observation.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memorange_policy as p

    p.io.save(p.file(7595, "verify"), *report())
