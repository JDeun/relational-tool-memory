"""R7911. Verify pooled error costs, audit choices and reader accuracy."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memomasknumorder_verify import _scores
from rtm_repair_memopreciseaudit_verify import _REFRESH
from rtm_repair_memopreciseaudit_verify import _policy as _audit_policy
from rtm_repair_memorevisebound_verify import _audit
from rtm_repair_memoreviseorder_verify import _RATES
from rtm_repair_memowhichside_verify import _votes


def _cost(previous):
    votes = _votes(previous["vote"], (2, 64, 2, 2, 2, 17))[..., 5]

    def accuracy(earlier_wrong):
        points = 0
        for truth in (0, 1):
            choice = votes[..., truth ^ earlier_wrong, truth]
            points += 2 * np.count_nonzero(choice == 1 - 2 * truth)
            points += np.count_nonzero(choice == 0)
        # Two half-points per vote for both truths, models, tools and orders.
        return points / (4 * np.prod(votes.shape[:3]))

    clean, wrong = accuracy(0), accuracy(1)
    return np.array([clean - wrong, clean + wrong - 1])


def _tickets(i, j, k, cost):
    # Compare the gains over leaving both records alone. The pooled costs
    # are multiples of 1/1024, so these small differences are exact.
    a, b = cost
    late = b * (j - k)
    early = late + a * (i - j)
    if max(early, late) <= 0:
        return 2, 0, 0
    if early == late:
        return 0, 1, 1
    return (0, 2, 0) if early > late else (0, 0, 2)


def _policy(previous):
    cost = _cost(previous)
    tickets = np.array([_tickets(*ijk, cost) for ijk in np.ndindex(13, 13, 13)])
    laws = np.array([_audit(i, 20) for i in range(10)], dtype=object)
    refresh = laws[list(_REFRESH)]
    denom = 2 * 20**36
    best = np.zeros((5, 4, 1, 3, 2))
    for row, (a, b) in enumerate(_RATES):
        # Count the two original histories first, then integrate the
        # independent refresh history. Keep counts as Python integers.
        pair = np.outer(laws[a], laws[b]).ravel()
        partial = pair @ tickets.reshape(13 * 13, 13 * 3)
        totals = refresh @ partial.reshape(13, 3)
        if not np.all(totals.sum(1) == denom):
            raise ValueError("Missing audit probability mass")
        # Only rechecking the earlier record reverses the pair. A new
        # response always occupies the last position.
        best[row, :, 0, 0, 0], best[row, :, 0, 1, 1], best[row, :, 0, 2, 0] = (
            totals.T / denom
        )

    controls = _audit_policy()
    action = np.concatenate((best, controls["action"][:, :, :5]), axis=2)
    return {**controls, "cost": cost, "action": action}


def verify(previous, z, x, y):
    policy = _policy(previous)
    _check({k: x[k] for k in policy}, policy)
    result = _scores(z, policy)
    _check({k: y[k] for k in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memomasknumskip_policy as p
    import rtm_repair_memoprecise_data as previous

    sources = (7885, 7903, 7909, 7910)
    paths = (
        previous.file(7885, "policy"),
        p.src.file(7903, "policy"),
        p.DEST,
        p.file(7910, "score"),
    )
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    meta = {
        "run": 7911,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Count half-points from the earlier RTM votes. Compare gains over skipping a recheck, integrate exact audit counts and replay the resulting observations for 19 readers.",
    }
    if save:
        p.io.save(p.file(7911, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
