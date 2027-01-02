"""R7529. Independently recalibrate three readers and count paired decisions."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_METHODS = (0, 4, 5, 10, 12)
_LAYOUT = (2, 32, 2, 2, 2, 2, 2, 16)


def _validate(x):
    paths = np.asarray(x["paths"])
    margin = np.asarray(x["margin"])
    if (
        paths.shape != _LAYOUT
        or paths.dtype.kind != "i"
        or not np.isin(paths, [-1, 0, 1]).all()
        or margin.shape != _LAYOUT
        or margin.dtype.kind != "f"
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Invalid frozen reader outputs")


def _calibrate(old):
    """Use only true-function requests. One operation supplies 16 decisions."""
    _validate(old)
    cut = np.empty((2, 3))
    rates = np.empty((2, 3, 2))
    for model, j in np.ndindex(2, 3):
        column = _METHODS[j]
        cells = []
        for alias, world in np.ndindex(2, 2):
            key = (
                model,
                slice(None),
                slice(None),
                alias,
                alias,
                slice(None),
                world,
                column,
            )
            strength = np.abs(old["margin"][key])
            vote = old["paths"][key]
            credit = np.where(vote == 0, 1, 2 * (vote == 1 - 2 * world))
            cells.append(np.column_stack([strength.ravel(), credit.ravel()]))
        strength, credit = np.vstack(cells).T
        values = np.sort(strength)
        cut[model, j] = (values[255] + values[256]) / 2
        high = strength > cut[model, j]
        for group in range(2):
            earned = credit[high == group]
            # Eight prior pairs add 128 trials and 192 half-points.
            rates[model, j, group] = (earned.sum() + 192) / (2 * (len(earned) + 128))
    return cut, rates


def decisions(old, x):
    cut, rates = _calibrate(old)
    _validate(x)
    r = np.asarray(x["prob"])
    if r.shape != _LAYOUT[:-3] or not np.isfinite(r).all() or ((r < 0) | (r > 1)).any():
        raise ValueError("Invalid frozen source probability")
    use = np.empty((*_LAYOUT[:-1], 5), dtype=bool)
    votes = np.empty(use.shape, dtype=np.int8)
    for model, j in np.ndindex(2, 5):
        column = _METHODS[j]
        reader = j if j < 3 else 0
        high = abs(x["margin"][model, ..., column]) > cut[model, reader]
        q = rates[model, reader][high.astype(int)]
        decision = r[model, ..., None, None] * q > 0.5
        use[model, ..., j] = decision
        copy = np.array([1, -1], dtype=np.int8)[:, None]
        votes[model, ..., j] = np.where(decision, x["paths"][model, ..., column], copy)
    return {"cut": cut, "rates": rates, "use": use, "votes": votes}


def _adjusted(items):
    """Enumerate all sign assignments jointly within each repeated style."""
    changes = items[..., :1] - items[..., 1:3]
    styles = changes[:, :16] + changes[:, 16:]
    draws = np.zeros((2, 1, 2), dtype=np.int64)
    for i in range(16):
        d = styles[:, i : i + 1]
        draws = np.concatenate((draws + d, draws - d), axis=1)
    counts = (abs(draws) >= abs(styles.sum(1, keepdims=True))).sum(1).ravel()
    order = np.argsort(counts)
    adjusted = np.empty(4)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(counts[order] * [4, 3, 2, 1]) / 65536
    )
    return adjusted.reshape(2, 2)


def _points(vote, truth):
    return np.where(vote == 0, 1, 2 * (vote == truth))


def recount(x, z):
    follow = np.asarray(x["follow"])
    if (
        follow.shape != _LAYOUT[:-3]
        or follow.dtype.kind != "b"
        or not (follow.sum((1, 3, 4)) == 64).all()
    ):
        raise ValueError("Unexpected thinning pool")
    paths = np.take(x["paths"], _METHODS, axis=-1)
    frozen = np.take(x["votes"], _METHODS, axis=-1)
    if np.any(z["use"] & ~follow[..., None, None, None]):
        raise ValueError("Using an answer outside the follow set")
    total = np.zeros((2, 32, 2, 5), dtype=np.int64)
    fixed = np.zeros((2, 5), dtype=np.int64)
    random = np.zeros((2, 5))
    for model, lang in np.ndindex(2, 2):
        copied = 0
        gain = np.zeros(5, dtype=np.int64)
        selected = np.zeros(5, dtype=np.int64)
        for mapping, request, slip, world in np.ndindex(2, 2, 2, 2):
            truth = 1 - 2 * (world if mapping == request else slip)
            key = (model, slice(None), lang, mapping, request, slip, world)
            total[model, :, lang] += _points(z["votes"][key], truth)
            fixed[model] += _points(frozen[key], truth).sum(0)
            copy = 2 * int(1 - 2 * slip == truth)
            copied += 32 * copy
            eligible = follow[key[:-2]]
            gain += (_points(paths[key][eligible], truth) - copy).sum(0)
            selected += z["use"][key].sum(0)
        # 64 eligible label decisions, crossed with two slips and two worlds.
        random[model] += copied + gain * selected / 256
    items = total.sum(2)
    accuracy = items.sum(1) / 2048
    language = total.sum(1) / 1024
    fixed = fixed / 2048
    random = random / 2048
    adjusted = _adjusted(items)
    valid = np.empty(2, dtype=bool)
    passed = np.empty((2, 2), dtype=bool)
    for m in range(2):
        valid[m] = (
            accuracy[m, 0] - fixed[m, 0] >= 0.01
            and accuracy[m, 0] - random[m, 0] >= 0.01
            and np.all(language[m, :, 0] >= 0.75)
            and accuracy[m, 3] >= fixed[m, 3]
            and np.array_equal(z["votes"][m, ..., 0], z["votes"][m, ..., 4])
        )
        for j in range(2):
            passed[m, j] = (
                accuracy[m, 0] - accuracy[m, j + 1] >= 0.02
                and np.all(language[m, :, 0] > language[m, :, j + 1])
                and adjusted[m, j] <= 0.05
            )
    return {
        "accuracy": accuracy,
        "fixed": fixed,
        "random": random,
        "language": language,
        "adjusted": adjusted,
        "valid": valid,
        "passed": passed,
    }


def verify(old, x, z, y):
    fresh = decisions(old, x)
    _check({k: z[k] for k in fresh}, fresh)
    result = recount(x, fresh)
    _check({k: y[k] for k in result}, result)
    return result


def report():
    import rtm_repair_memobranch_data as branch
    import rtm_repair_memocert_policy as p
    import rtm_repair_memofrozen_data as frozen

    io, pins = p.io, p.PINS
    old = io.load(branch.file(7506, "policy"), pins[7506])
    x = io.load(frozen.file(7524, "policy"), pins[7524])
    z = io.load(p.file(7527, "policy"), pins[7527])
    y = io.load(p.file(7528, "score"), pins[7528])
    return {
        "run": 7529,
        "registration": p.REG,
        "sources": [pins[n] for n in (7506, 7524, 7527, 7528)],
        "layout": "Refit median bins and smoothed reader rates on historical function calls. Verify conditional choices, equal-count random controls and four paired style tests.",
    }, verify(old, x, z, y)


if __name__ == "__main__":
    import rtm_repair_memocert_policy as p

    p.io.save(p.file(7529, "verify"), *report())
