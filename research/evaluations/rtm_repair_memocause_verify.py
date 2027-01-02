"""R7619. Rebuild observable cause classes and response routes from R7611 and R7614."""

from collections import defaultdict

import numpy as np
from rtm_repair_apimemo_verify import _check


def _situations(t):
    # Eighteen equal units per target. The two single corruptions have
    # three units each, and the six other donors have one each.
    yield 0, (t, t), 6
    yield 1, (t ^ 1, t), 3
    yield 1, (t, t ^ 1), 3
    for donor in range(8):
        if donor // 2 != t // 2:
            yield 2, (donor, donor), 1


def _inputs(d, x):
    runs = np.asarray(d["runs"])
    pick = np.asarray(x["pick"])
    if (
        runs.shape != (32, 3, 3)
        or pick.shape != (32, 8, 8)
        or pick.dtype.kind not in "iu"
        or not np.isin(pick, [0, 1, 2]).all()
    ):
        raise ValueError("Invalid calls or first-choice probabilities")
    actions, full = np.asarray(x["actions"]), np.asarray(x["full"])
    if actions.shape != (2, 32, 8, 8, 8, 5, 5) or full.shape != (2, 32, 8, 8, 8, 5):
        raise ValueError("Unexpected route shape")
    if any(a.dtype.kind != "i" or a.min() < -1 or a.max() > 1 for a in (actions, full)):
        raise ValueError("Expected signed votes")
    # The first reader is the feedback route. Each sign sum spans eight
    # contexts; its integer twice-credit is 8 + target_sign * sum.
    votes = np.stack((actions[..., 0, :], full), axis=-1).sum(axis=2)
    return runs, pick, votes


def recount(d, x):
    runs, pick, votes = _inputs(d, x)
    observed = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    cases = []
    for i, world in np.ndindex(32, 2):
        start = 4 * (i // 4)
        pairs = [tuple(runs[start + j, :2, k + 1]) for j, k in np.ndindex(4, 2)]
        if len(set(pairs)) != 8:
            raise ValueError("Expected eight distinct two-call signatures")
        t = 2 * (i % 4) + world
        both = votes[:, i, t, t, 0]
        for cause, (a, b), weight in _situations(t):
            record = (pairs[a][0], pairs[b][1])
            # The two replayed replies are fixed by (i,world). A donor
            # identifier would wrongly separate indistinguishable causes.
            observed[i, world, record][cause] += weight
            changed = (record[0] != pairs[t][0], record[1] != pairs[t][1])
            left = int(pick[i, a, b])
            for first, n in enumerate((left, 2 - left)):
                if n == 0:
                    continue
                mismatch = int(changed[first])
                # The fresh reply replaces the replayed side even when
                # its value happened to coincide with a foreign reply.
                aa, bb = (t, b) if first == 0 else (a, t)
                action = (3 if mismatch else 1) + first
                one = votes[:, i, aa, bb, action]
                points = 8 + (1 - 2 * world) * np.stack((one, both))
                cases.extend([(cause, mismatch, sum(changed), points)] * (weight * n))

    cause, changed, all_changes, credit = (
        np.asarray(column) for column in zip(*cases, strict=True)
    )
    np.testing.assert_array_equal(np.bincount(cause), [768] * 3)
    # Four deterministic rules on the equiprobable atoms. The fifth rule
    # independently mixes the one-call and two-call policies at one global rate.
    result = []
    for again in (changed, np.zeros_like(changed), 1 - changed, np.ones_like(changed)):
        pred = np.where(again, all_changes, changed)
        counts = np.bincount(3 * cause + pred, minlength=9).reshape(3, 3)
        responses = credit[np.arange(len(cases)), again].mean(axis=0) / 16
        result.append((1 + again.mean(), counts / 768, responses))
    rate = changed.mean()
    result.append(
        tuple(
            (1 - rate) * one + rate * both
            for one, both in zip(result[1], result[3], strict=True)
        )
    )
    calls, confusion, response = (
        np.asarray(column) for column in zip(*result, strict=True)
    )
    bound = sum(int(counts.max()) for counts in observed.values()) / (64 * 18)
    return {
        "accuracy": np.trace(confusion, axis1=1, axis2=2) / 3,
        "calls": calls,
        "confusion": confusion,
        "response": response.transpose(1, 0, 2),
        "bound": np.array(bound),
    }


def verify(d, x, z, y):
    """The R7617 decision table is deliberately bypassed for this recount."""
    fresh = recount(d, x)
    _check({k: y[k] for k in fresh}, fresh)
    return fresh


def report():
    import rtm_repair_memocause_policy as p
    import rtm_repair_memoprobe_data as src
    import rtm_repair_memoprobe_policy as policy

    sources = (7611, 7614, 7617, 7618)
    paths = (src.DEST, policy.DEST, p.DEST, p.file(7618, "score"))
    result = verify(
        *(p.io.load(path, p.PINS[n]) for path, n in zip(paths, sources, strict=True))
    )
    return {
        "run": 7619,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Reconstruct uniform atoms from the original answers and first-choice routes. Merge causes with identical observable replies to check the information bound.",
    }, result


if __name__ == "__main__":
    import rtm_repair_memocause_policy as p

    p.io.save(p.file(7619, "verify"), *report())
