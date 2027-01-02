"""R7878. Replay which slot is refreshed and where it is presented."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes


def _policy(probe):
    original = _values(probe["older"], (64, 2, 2, 2, 5, 7))
    if original.min() < -1e-12 or original.max() > 1 + 1e-12:
        raise ValueError("Invalid prior selection probability")
    return {
        "older": np.take(original, [0, 0, 1, 3, 2, 0], axis=-1),
        "last": np.array([1.0, 0.0, 1.0, 1.0, 1.0, 0.5]),
    }


def _scores(z, older, last):
    v = _votes(z["vote"], (2, 64, 2, 2, 2, 15))
    # When refreshing the newer slot, chronological presentation already
    # puts it last. Arm one never changes either presentation order.
    flip_new = 1 - last
    flip_new[1] = 0
    signed = np.zeros((64, 2, 2, 2, 5, 6))
    swaps = np.zeros((64, 2, 5, 6))
    rates = np.asarray(_RATES)
    for t, h, b in np.ndindex(2, 2, 2):
        mass = np.where([h != t, b != t], rates, 20 - rates).prod(1)[:, None]
        early = older[:, :, h, b] * mass
        recent = mass - early
        swap_early = early * last
        swap_recent = recent * flip_new
        swaps += swap_early + swap_recent
        # Distribute signed tickets to final (order, first, last) states.
        sign = 1 - 2 * t
        signed[:, :, t, b] += sign * (early - swap_early)
        signed[:, :, h, t] += sign * (recent - swap_recent)
        signed[:, ::-1, b, t] += sign * swap_early
        signed[:, ::-1, t, h] += sign * swap_recent
    points = np.einsum("mtjhbz,tjhbep->mtezp", v, signed, optimize=True)
    # Four tools, two orders, two truths and 400 error tickets per family.
    groups = 0.5 + points.reshape(2, 16, 4, 5, 15, 6).sum(2) / 12800
    return {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "swapRate": swaps.reshape(16, 8, 5, 6).sum(1) / 6400,
    }


def verify(z, probe, x, y):
    policy = _policy(probe)
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, **policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memoreviselatest_policy as p

    sources = (7861, 7867, 7876, 7877)
    paths = (p.src.file(7861, "policy"), p.probe.DEST, p.DEST, p.file(7877, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7878,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Collect the frozen recheck rules. Route signed error tickets to each final pair of observations and presentation order, preserving both chronological branches. Count order changes separately.",
    }
    if save:
        p.io.save(p.file(7878, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
