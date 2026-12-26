"""R7730. Exact two-step equivalence and independent replay by observation interval."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memodrift_verify import _binary
from rtm_repair_memopairgoal_verify import recount


def _powers(rate):
    # Work with integer numerators over 20, including the equality of the
    # two squared transition matrices. Rows are old states, columns new.
    p = round(float(rate) * 20)
    if p not in (6, 7, 8) or abs(rate - p / 20) > 1e-12:
        raise ValueError("Unexpected marginal change rate")
    xor = np.bitwise_xor.outer(np.arange(4), np.arange(4))
    laws = np.array([[20 - 2 * p + c, p - c, p - c, c] for c in (0, 2 * p - 10)])
    one = laws[:, xor]
    two = one @ one
    np.testing.assert_array_equal(two[0], two[1])
    np.testing.assert_array_equal(one.sum(-1), 20)
    if np.array_equal(one[0], one[1]):
        raise ValueError("Missing odd-interval identification")
    return np.stack([one / 20, two / 400, (two @ one) / 8000])


def _schedule():
    t = np.arange(1, 65)
    varying = np.isin(t % 4, [2, 3])
    audit = np.column_stack(
        [varying, varying, varying, t % 2 == 1, t % 2 == 0, varying]
    )
    np.testing.assert_array_equal(audit.reshape(32, 2, 6).sum(1), 1)
    return audit


def decisions(start, truth, rate, cause):
    audit = _schedule()
    s, n = truth.shape[:2]
    powers = np.stack([_powers(p) for p in rate])
    ledger = np.concatenate((start[:, :, None], truth), axis=2)
    code = 2 * ledger[..., 0] + ledger[..., 1]
    pick = np.empty((s, n, 64, 6, 2), np.int8)
    reverse = np.zeros((s, n, 64, 6), bool)
    rows = np.arange(s)[:, None]
    for mode in range(6):
        ticks = np.flatnonzero(audit[:, mode]) + 1
        # At t=0 both versions are known. Gather last observations without
        # conditioning on any state between successive purchased checks.
        last = np.maximum.accumulate(np.where(audit[:, mode], np.arange(1, 65), 0))
        pick[:, :, :, mode] = ledger[:, :, last]
        if mode == 2:
            continue
        if mode == 5:
            reverse[:, :, :, mode] = ((cause == 0) & ~audit[:, mode])[:, None, :]
            continue
        posterior = np.full((s, n, 2), 0.5)
        previous = 0
        for i, t in enumerate(ticks):
            distance = t - previous
            pair = powers[:, distance - 1].transpose(0, 2, 3, 1)
            likelihood = pair[rows, code[:, :, previous], code[:, :, t]]
            prior = posterior if mode == 1 else (15 * posterior + 0.5) / 16
            joint = prior * likelihood
            total = joint.sum(-1, keepdims=True)
            if np.any(total <= 0):
                raise ArithmeticError("Impossible observation")
            posterior = joint / total
            # A policy can flip the relation only after the present audit
            # and strictly before the next one. No flip before audit one.
            stop = ticks[i + 1] - 1 if i + 1 < len(ticks) else 64
            reverse[:, :, t:stop, mode] = (posterior[..., 0] > 0.5 + 1e-12)[..., None]
            previous = t
    return {"audit": audit, "pick": pick, "reverse": reverse}


def verify(x, z, y):
    start = _binary(z["start"], (12, 512, 2))
    truth = _binary(z["truth"], (12, 512, 64, 2))
    rate = np.asarray(z["rate"])
    np.testing.assert_allclose(
        rate, np.repeat([0.30, 0.35, 0.40], 4), atol=1e-12, rtol=0
    )
    cause = _binary(z["cause"], (12, 64))
    fixed = np.repeat([0, 1, 0, 1], 64).reshape(4, 64)
    fixed[2:, 32:] ^= 1
    np.testing.assert_array_equal(cause, np.tile(fixed, (3, 1)))
    fresh = decisions(start, truth, rate, cause)
    _check({key: z[key] for key in fresh}, fresh)
    metrics = recount(x, truth, fresh["pick"], fresh["reverse"])
    _check({key: y[key] for key in metrics}, metrics)
    return metrics


def report():
    import rtm_repair_memophase_policy as p
    import rtm_repair_memoselective_data as src

    x = p.io.load(src.file(7722, "policy"), p.PINS[7722])
    z = p.io.load(p.file(7728, "policy"), p.PINS[7728])
    y = p.io.load(p.file(7729, "score"), p.PINS[7729])
    return {
        "run": 7730,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7722, 7728, 7729)],
        "layout": "Prove equality of two-step transition matrices using integer arithmetic. Replay six audit schedules by interval likelihoods and verify records, parity and response scores.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memophase_policy as p

    p.io.save(p.file(7730, "verify"), *report())
