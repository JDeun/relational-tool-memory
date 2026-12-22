"""R7893. Refit the historical selector and replay placement for every reader."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memofactor_verify import _values
from rtm_repair_memoreviselatest_verify import _policy as _placement
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memoreviseprobe_verify import _ability, _older
from rtm_repair_memowhichside_verify import _votes


def _policy(d):
    # The additional 38 columns influence the readers only. Reuse the
    # independent R7869 fit on development labels and the original features.
    train = _values(d["trainKey"], (1024, 3, 57))
    test = _values(d["testKey"], (64, 2, 2, 2, 2, 3, 57))
    coef, ability = _ability({"runs": d["trainRuns"]}, train[..., :19], test[..., :19])
    placement = _placement({"older": _older(ability)})
    return {
        **placement,
        "coef": coef,
        "ability": ability,
        "rates": np.asarray(_RATES) / 20,
    }


def _scores(z, policy):
    v = _votes(z["vote"], (2, 64, 2, 2, 2, 17))
    rates = np.asarray(_RATES)
    signed = np.zeros((64, 2, 2, 2, 5, 6))
    swaps = np.zeros((64, 2, 5, 6))
    for t, h, b, slot in np.ndindex(2, 2, 2, 2):
        old = policy["older"][:, :, h, b]
        mass = np.where([h != t, b != t], rates, 20 - rates).prod(1)[:, None]
        tickets = mass * (old if slot == 0 else 1 - old)
        # Chronological replay never changes the position of either record.
        reverse = policy["last"].copy()
        if slot == 1:
            reverse = 1 - reverse
        reverse[1] = 0
        swaps += tickets * reverse
        u, w = (t, b) if slot == 0 else (h, t)
        # An order reversal exchanges both input identities and their values.
        signed[:, :, u, w] += (1 - 2 * t) * tickets * (1 - reverse)
        signed[:, ::-1, w, u] += (1 - 2 * t) * tickets * reverse
    points = np.einsum("mtjhbz,tjhbep->mtezp", v, signed, optimize=True)
    # 4 tools x 2 orders x 2 truths x 400 observation tickets per family.
    groups = 0.5 + points.reshape(2, 16, 4, 5, 17, 6).sum(2) / 12800
    return {
        "groups": groups,
        "summary": groups.mean((1, 2)),
        "swapRate": swaps.reshape(16, 8, 5, 6).sum(1) / 6400,
    }


def verify(d, z, x, y):
    policy = _policy(d)
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memopreciselast_policy as p

    sources = (7882, 7885, 7891, 7892)
    paths = (p.src.DEST, p.src.file(7885, "policy"), p.DEST, p.file(7892, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7893,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Fit the original 19-feature selector on development data. Count audit histories, route corrected observations to both presentation orders and recount all 17 readers and order-change rates.",
    }
    if save:
        p.io.save(p.file(7893, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
