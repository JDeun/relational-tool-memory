"""R7896. Exact three-source audit counts and reader-independent error rates."""

from itertools import product

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes

_REFRESH = (0, 2, 5, 9)


def _routes(a, b, c):
    # Four tickets per policy allow two independent fair tie breaks:
    # which source to recheck and how to order the retained records.
    tickets = np.zeros((6, 3, 2), dtype=np.int8)
    for selected in range(2):
        original = (a, b)
        if original[selected] < max(original):
            continue
        weight = 1 if a == b else 2
        replace = selected + 1
        conditional = replace if c < original[selected] else 0
        for arm, slot in enumerate(
            (conditional, replace, 0, conditional, conditional, replace)
        ):
            if arm < 4:
                swap = int(arm < 2 and slot == 1)
                tickets[arm, slot, swap] += 2 * weight
                continue
            retained = list(original)
            if slot:
                retained[slot - 1] = c
            # A rejected recheck can still trigger reordering in arm four.
            left, right = retained
            tickets[arm, slot, 0] += weight * ((left >= right) + (left > right))
            tickets[arm, slot, 1] += weight * ((left <= right) + (left < right))
    return tickets


def _policy():
    choices = np.stack([_routes(*row) for row in product(range(13), repeat=3)])
    # Every error probability is an integer twentieth. Multiply the exact
    # integer binomial counts for three independent sets of twelve audits.
    laws = {i: _audit(i, 20) for i in range(10)}
    histories = np.array(
        [
            [u * v * w for u, v, w in product(laws[a], laws[b], laws[c])]
            for a, b in _RATES
            for c in _REFRESH
        ],
        dtype=object,
    )
    totals = (histories @ choices.reshape(-1, 36)).reshape(5, 4, 6, 3, 2)
    denom = 4 * 20**36
    if not np.all(totals.sum((-1, -2)) == denom):
        raise ValueError("Missing audit probability mass")
    return {
        "rates": np.array(_RATES) / 20,
        "error": np.array(_REFRESH) / 20,
        "action": np.asarray(totals / denom, dtype=float),
    }


def _scores(z, policy):
    votes = _votes(z["vote"], (2, 64, 2, 2, 2, 17))

    # After averaging over both truths, neither error and an earlier-only
    # error determine both remaining cases by answer complementation.
    def endpoint(earlier_wrong):
        a = votes[:, :, :, earlier_wrong, 0]
        b = votes[:, :, :, 1 - earlier_wrong, 1]
        return 0.5 + (a - b).reshape(2, 16, 8, 17).mean(2) / 4

    clean = endpoint(0)[:, :, None, None, :, None]
    wrong = endpoint(1)[:, :, None, None, :, None]
    left = np.zeros((5, 4, 6))
    right = np.zeros_like(left)
    a, b = policy["rates"].T[:, :, None, None]
    c = policy["error"][None, :, None]
    # Both time orders have equal probability. Flipping the records
    # therefore exchanges the role-specific error rates. No independence
    # between the final two errors is required for this linear identity.
    for slot, (u, v) in enumerate(((a, b), (c, b), (a, c))):
        normal, swap = np.moveaxis(policy["action"][..., slot, :], -1, 0)
        left += normal * u + swap * v
        right += normal * v + swap * u
    first, last = left[:, :, None, :], right[:, :, None, :]
    groups = (1 - first - last) * clean + (first - last) * wrong + last
    return {"groups": groups, "summary": groups.mean((1, 2, 3))}


def verify(z, x, y):
    policy = _policy()
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memopreciseaudit_policy as p

    sources = (7885, 7894, 7895)
    paths = (p.src.file(7885, "policy"), p.file(7894, "policy"), p.file(7895, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7896,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Count three audit histories with integer binomial weights and two independent tie breaks. Compute the final errors by role and recover all reader scores from the two complementary endpoints.",
    }
    if save:
        p.io.save(p.file(7896, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
