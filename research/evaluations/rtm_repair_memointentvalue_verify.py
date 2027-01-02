"""R7800. Replay allocation at each display with explicit version errors."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memointentcheck_verify import _NEXT, _observed
from rtm_repair_memowhichside_verify import _votes


def _priority(side, small):
    # For either version of the peer, the side's output must be the same.
    left, right = side[:, :, :, 0], side[:, :, :, 1]
    np.testing.assert_array_equal(left[:, ::2], left[:, 1::2])
    np.testing.assert_array_equal(right[:, :2], right[:, 2:])
    changes = (left[:, 0] != left[:, 2]).astype(np.int8) - (
        right[:, 0] != right[:, 1]
    ).astype(np.int8)
    changed = changes.reshape(2, 64, 2, 1, 1, 8, 1, 2)
    margin, impact = np.broadcast_arrays(small[..., None, :3, None], changed)
    return np.stack((margin, impact, np.where(impact == 0, margin, impact)), axis=-2)


def _outcomes(side, ref):
    joint = np.take(_votes(ref["vote"], (2, 4, 1024, 37)), (0, 18), axis=-1)
    _, _, fl, fr, rev = np.array(list(np.ndindex(64, 2, 2, 2, 2))).T
    # A paid check fixes one side. At most one error can remain. Cases
    # in order are both restored, right still wrong and left still wrong.
    table = np.zeros((2, 1024, 3, 2, 4))
    for err in range(3):
        cell = table[:, :, err]
        cell[..., 0] = 1 if err == 0 else 0.5
        cell[..., 1] = int(err == 0)
        for truth in range(4):
            observed = truth ^ err
            a = 1 - 2 * (fl ^ (truth >> 1))
            b = 1 - 2 * (fr ^ (truth & 1))
            s = a * b * (1 - 2 * rev)
            left = side[:, observed, :, 0] * a[:, None]
            right = side[:, observed, :, 1] * b[:, None]
            pair = joint[:, observed] * s[:, None]
            # Average the four equiprobable worlds but never combine
            # display rows before applying that row's allocation.
            cell[..., 2] += (2 + left + right) / 16
            cell[..., 3] += (1 + pair) / 8
    return table.reshape(2, 64, 2, 8, 3, 2, 4)


def _remaining(order, wrong, drift):
    miss = wrong * (1 - drift) + (1 - wrong) * drift
    left = miss[:, :, :, :, None, None, :3, None, None]
    right = miss[:, _NEXT, :, None, :, None, :3, None, None]
    check_left = (1 + order) / 2
    # The query pair is uniform. If the left tool is checked, only the
    # right mismatch matters, irrespective of the old left prediction.
    right_error = (check_left * right).mean((3, 4))
    left_error = ((1 - check_left) * left).mean((3, 4))
    return np.stack((1 - right_error - left_error, right_error, left_error), axis=-1)


def reconstruct(ref, d, m, prior):
    small, wrong = _observed(m)
    _check({"order": prior["order"]}, {"order": small})
    side = np.take(_votes(d["vote"], (2, 4, 1024, 2, 8)), (0, 4), axis=-1)
    order = _priority(side, small)
    table = _outcomes(side, ref)
    groups = np.empty((2, 16, 3, 3, 3, 2, 4))
    for j, drift in enumerate((0.0, 0.25, 0.5)):
        prob = _remaining(order, wrong, drift)
        scores = np.einsum("mildrpbe,mildebk->mirpbk", prob, table) / 16
        groups[:, :, j] = scores.reshape(2, 16, 4, 3, 3, 2, 4).mean(2)
    np.testing.assert_array_equal(groups[:, :, 2, ..., 0], 0.75)
    return order, {"groups": groups, "overall": groups.mean(1)}


def verify(ref, d, m, prior, z, y):
    order, metrics = reconstruct(ref, d, m, prior)
    _check({"order": z["order"]}, {"order": order})
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memoeditmap_data as base
    import rtm_repair_memofixedref_data as prev
    import rtm_repair_memointentcheck_policy as check
    import rtm_repair_memointentmix_policy as mix
    import rtm_repair_memointentvalue_policy as p

    sources = (7774, 7780, 7792, 7795, 7798, 7799)
    paths = (
        base.file(7774, "policy"),
        prev.file(7780, "policy"),
        mix.file(7792, "policy"),
        check.file(7795, "policy"),
        p.file(7798, "policy"),
        p.file(7799, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7800,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Check peer invariance and both recorded outputs per display. Enumerate four true version assignments and the three residual error patterns after a single check. Weight each display before aggregation.",
    }
    if save:
        p.io.save(p.file(7800, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
