"""R7535. Enumerate observable-action payoffs from the original R7530 table."""

import numpy as np
from rtm_repair_apimemo_verify import _check

_RATES = ((1, 7), (2, 5), (4, 4), (5, 2), (7, 1))
# Each truth is equally likely, two errors and the repeat use twentieths,
# and a tie earns one of two half-points, for each of 32 times 8 contexts.
_DEN = 2 * 20**3 * 2 * 32 * 8


def decisions(old):
    votes = np.asarray(old["votes"])
    pick = np.asarray(old["pick"])
    rates = np.asarray(old["rates"])
    if (
        votes.shape != (3, 32, 8, 2, 2, 3)
        or votes.dtype.kind != "i"
        or not np.isin(votes, (-1, 0, 1)).all()
        or pick.shape != (3, 32, 8, 2, 2, 6)
        or not np.isin(pick, (0, 0.5, 1)).all()
        or not np.array_equal(rates, np.array(_RATES) / 20)
    ):
        raise ValueError("Unexpected R7530 decisions or error rates")
    return {"votes": votes[..., 0], "pick": pick, "rates": rates}


def _masses(v, p, q):
    """Integrate truth and repeat outcomes before exposing any choices."""
    mass = np.zeros((3, 3, 32, 8, 2, 2, 3), dtype=np.int64)
    modes = np.array([[20, 0, 0], [18, 2, 0], [9, 1, 10]])
    for truth, bad_past, bad_check in np.ndindex(2, 2, 2):
        a = truth ^ bad_past
        b = truth ^ bad_check
        likelihood = (p if bad_past else 20 - p) * (q if bad_check else 20 - q)
        for branch in range(3):
            # A copy leaves the selected observation unchanged, including errors.
            past = a if branch == 2 else truth ^ branch
            check = b if branch == 2 else truth ^ branch
            answers = np.stack(
                [v[..., past, b], v[..., a, check], v[..., a, b]], axis=-1
            )
            credit = np.where(answers == 0, 1, 2 * (answers == 1 - 2 * truth))
            weight = likelihood * modes[:, branch]
            mass[..., a, b, :] += credit[:, None] * weight[None, :, None, None, None]
    return mass


def _best(mass):
    """Only an observed record pair and the ordinary context may index a decision."""
    return np.stack([mass[..., :n].max(-1).sum((2, 3, 4, 5)) for n in (2, 3)], -1)


def rebuild(old):
    z = decisions(old)
    known = np.zeros((3, 3, 2), dtype=np.int64)
    pooled = 0
    for p, q in _RATES:
        mass = _masses(z["votes"], p, q)
        known += _best(mass)
        pooled = pooled + mass
    den = _DEN * len(_RATES)
    cap = _best(pooled) / den
    shared = _best(pooled[:2] - pooled[2:]) / den
    # Recreate each fixed strategy from its stored selection probabilities.
    means = np.empty((3, 3, 7))
    for rule in range(6):
        weight = (2 * z["pick"][..., rule]).astype(np.int64)[:, None]
        fixed = pooled[..., 0] * weight + pooled[..., 1] * (2 - weight)
        means[..., rule] = fixed.sum((2, 3, 4, 5)) / (2 * den)
    means[..., 6] = pooled[..., 2].sum((2, 3, 4, 5)) / den
    return {
        "cap": cap,
        "known": known / den,
        "shared": shared,
        "gain": cap[:2] - means[2, :, 0, None],
        "means": means,
    }


def verify(old, z, y):
    frozen = decisions(old)
    _check({k: z[k] for k in frozen}, frozen)
    calculated = rebuild(old)
    _check({k: y[k] for k in calculated}, calculated)
    return calculated


def report():
    import rtm_repair_memorepeat_policy as prior
    import rtm_repair_memorepeatcap_policy as p

    io, pins = p.io, p.PINS
    old = io.load(prior.DEST, pins[7530])
    reference = io.load(prior.file(7531, "score"), pins[7531])
    z = io.load(p.DEST, pins[7533])
    y = io.load(p.file(7534, "score"), pins[7534])
    calculated = verify(old, z, y)
    _check({"means": reference["means"]}, {"means": calculated["means"]})
    return {
        "run": 7535,
        "registration": p.REG,
        "sources": [pins[n] for n in (7530, 7531, 7533, 7534)],
        "layout": "Enumerate truth, record errors and possible replacements from R7530. Verify fixed policies and maximize only after pooling over hidden states, separately for known and unknown rates.",
    }, calculated


if __name__ == "__main__":
    import rtm_repair_memorepeatcap_policy as p

    p.io.save(p.file(7535, "verify"), *report())
