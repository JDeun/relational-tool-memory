"""R7797. Enumerate residual version errors and replay both output readers."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memowhichside_verify import _votes

_NEXT = np.roll(np.arange(64).reshape(16, 4), -1, axis=1).ravel()


def _observed(m):
    vote = _votes(m["vote"], (2, 64, 2, 2, 6))
    margins = np.asarray(m["margins"])
    if (
        margins.shape != vote.shape
        or margins.dtype.kind != "f"
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Invalid intent margins")
    left = abs(margins[:, :, :, :, None, :])
    right = abs(margins[:, _NEXT, :, None, :, :])
    order = (left < right).astype(np.int8) - (left > right).astype(np.int8)
    wrong = (1 - vote * np.array([1, -1])[:, None]) / 2
    return order, wrong


def _table(ref, d):
    # Rows index the XOR difference between actual and read versions. The
    # independent random version mappings keep every read world equiprobable.
    side = np.take(_votes(d["vote"], (2, 4, 1024, 2, 8)), (0, 4), axis=-1)
    joint = np.take(_votes(ref["vote"], (2, 4, 1024, 37)), (0, 18), axis=-1)
    table = np.zeros((2, 64, 2, 4, 2, 4))
    _, _, fl, fr, rev = np.array(list(np.ndindex(64, 2, 2, 2, 2))).T
    for err in range(4):
        block = table[:, :, :, err]
        block[..., 0] = 1 - err.bit_count() / 2
        block[..., 1] = int(err == 0)
        for observed in range(4):
            actual = observed ^ err
            left = 1 - 2 * (fl ^ (actual >> 1))
            right = 1 - 2 * (fr ^ (actual & 1))
            target = left * right * (1 - 2 * rev)
            a = side[:, observed, :, 0] * left[:, None]
            b = side[:, observed, :, 1] * right[:, None]
            pair = joint[:, observed] * target[:, None]
            block[..., 2] += ((2 + a + b) / 4).reshape(2, 64, 2, 8, 2).mean(3) / 4
            block[..., 3] += ((1 + pair) / 2).reshape(2, 64, 2, 8, 2).mean(3) / 4
    return table


def _distribution(order, wrong, rate):
    # A drift undoes a pre-existing assignment error on that side.
    miss = wrong * (1 - rate) + (1 - wrong) * rate
    left = miss[:, :, :, :, None, :]
    right = miss[:, _NEXT, :, None, :, :]
    choose_left = np.stack(
        (np.full(order.shape, 0.5), (1 + order) / 2, (1 - order) / 2), axis=-1
    )
    prob = np.zeros((*order.shape, 5, 4))
    for err in range(4):
        mass = (left if err & 2 else 1 - left) * (right if err & 1 else 1 - right)
        prob[..., 0, err] += mass
        prob[..., 1:4, err & 1] += mass[..., None] * choose_left
        prob[..., 1:4, err & 2] += mass[..., None] * (1 - choose_left)
        prob[..., 4, 0] += mass
    np.testing.assert_array_equal(prob.sum(-1), 1.0)
    return prob.mean((3, 4))


def reconstruct(ref, d, m):
    order, wrong = _observed(m)
    table = _table(ref, d)
    groups = np.empty((2, 16, 3, 6, 5, 2, 4))
    for i, rate in enumerate((0.0, 0.25, 0.5)):
        prob = _distribution(order, wrong, rate)
        # Pair each display only with intent requests from its own language.
        result = np.einsum("milrpw,milwbk->mirpbk", prob, table) / 2
        groups[:, :, i] = result.reshape(2, 16, 4, 6, 5, 2, 4).mean(2)
    np.testing.assert_array_equal(groups[:, :, 2, :, 1:4, :, 0], 0.75)
    return order, {"groups": groups, "overall": groups.mean(1)}


def verify(ref, d, m, z, y):
    order, metrics = reconstruct(ref, d, m)
    _check({"order": z["order"]}, {"order": order})
    _check({key: y[key] for key in metrics}, metrics)
    return metrics


def report(*, save=False):
    import rtm_repair_memoeditmap_data as base
    import rtm_repair_memofixedref_data as prev
    import rtm_repair_memointentcheck_policy as p
    import rtm_repair_memointentmix_policy as mix

    sources = (7774, 7780, 7792, 7795, 7796)
    paths = (
        base.file(7774, "policy"),
        prev.file(7780, "policy"),
        mix.file(7792, "policy"),
        p.file(7795, "policy"),
        p.file(7796, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    metadata = {
        "run": 7797,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Enumerate four residual error patterns against all four observed worlds and all matching-language displays. Mix only the errors left on unverified sides for each request pair.",
    }
    if save:
        p.io.save(p.file(7797, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
