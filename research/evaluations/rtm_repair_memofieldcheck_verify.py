"""R7812. Enumerate actual versions, selected records and audited replacements."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memointent_verify import _numeric
from rtm_repair_memowhichside_verify import _votes

_NEXT = np.array([4 * (i // 4) + (i + 1) % 4 for i in range(64)])
_RATES = np.array([0.0, 0.25, 0.5])


def _priority(margins):
    strength = np.abs(margins)
    left = strength[:, :, :, :, None, :]
    right = strength[:, _NEXT, :, None, :, :]
    return np.where(left < right, 1, np.where(left > right, -1, 0)).astype(np.int8)


def _probability(sign, candidate):
    """A tie selects each candidate independently with equal probability."""
    return np.where(sign == 0, 0.5, sign == (1 if candidate == 0 else -1))


def _outcomes(output):
    # Evaluate each pair of selected records even when one or both are stale.
    table = np.empty((2, 2, 2, 2, 64, 4))
    for a, b, i, j in np.ndindex(2, 2, 2, 2):
        left = _probability(output[:, i], a)
        right = _probability(output[_NEXT, j], b)
        row = table[a, b, i, j]
        row[:, 0] = ((i == a) + (j == b)) / 2
        row[:, 1] = (i, j) == (a, b)
        row[:, 2] = (left + right) / 2
        row[:, 3] = left * right
    return table


def _scores(vote, order, output):
    table = _outcomes(output)
    groups = np.zeros((2, 16, 3, 3, 5, 4))
    for q, r, a, b in np.ndindex(2, 2, 2, 2):
        # q and r are independent uniform requests. a and b are the current
        # identities after independent changes, unknown at selection time.
        mass = (
            np.where(a == q, 1 - _RATES, _RATES)
            * np.where(b == r, 1 - _RATES, _RATES)
            / 4
        )
        ranking = order[:, :, :, q, r]
        audit_left = _probability(ranking, 0)[..., None]
        values = np.zeros((*ranking.shape, 5, 4))
        for i, j in np.ndindex(2, 2):
            chance = _probability(vote[:, :, :, q], i) * _probability(
                vote[:, _NEXT][:, :, :, r], j
            )
            outcomes = table[a, b, :, :, None, :, None, None, :]
            left, right = outcomes[a, j], outcomes[i, b]
            options = np.stack(
                np.broadcast_arrays(
                    outcomes[i, j],
                    (left + right) / 2,
                    audit_left * left + (1 - audit_left) * right,
                    audit_left * right + (1 - audit_left) * left,
                    outcomes[a, b],
                ),
                axis=-2,
            )
            values += chance[..., None, None] * options
        by_group = values.reshape(2, 16, 4, 2, 3, 5, 4).mean((2, 3))
        groups += mass[:, None, None, None] * by_group[:, :, None]
    return {"groups": groups, "overall": groups.mean(1)}


def verify(z, y):
    shape = (2, 64, 2, 2, 3)
    margins = _numeric(z["margins"], shape)
    vote = _votes(z["vote"], shape)
    output = _votes(z["output"], (64, 2))
    order = _priority(margins)
    _check({"order": z["order"]}, {"order": order})
    result = _scores(vote, order, output)
    _check({key: y[key] for key in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memofieldcheck_policy as p

    sources = (7810, 7811)
    z = p.io.load(p.file(7810, "policy"), p.PINS[7810])
    y = p.io.load(p.file(7811, "score"), p.PINS[7811])
    result = verify(z, y)
    metadata = {
        "run": 7812,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Enumerate request pairs, actual versions and both record choices. Apply audits to individual records and tally version and next-output accuracy separately.",
    }
    if save:
        p.io.save(p.file(7812, "verify"), metadata, result)
    return metadata, result


if __name__ == "__main__":
    report(save=True)
