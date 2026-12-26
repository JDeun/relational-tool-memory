"""R7736. Verify sparse checks using the binary transition eigenvalues."""

import numpy as np
from rtm_repair_apimemo_verify import _check
from rtm_repair_memodrift_verify import _binary
from rtm_repair_memopairgoal_verify import recount

_RATES = (0.30, 0.35, 0.40, 0.28, 0.33, 0.38)


def _likelihood(rate):
    # The two single-bit characters have eigenvalue 1-2p. The parity
    # character has eigenvalue 1-4p for cause zero and its negative for
    # cause one. Invert the four characters after d independent steps.
    r = round(100 * float(rate))
    if abs(rate - r / 100) > 1e-12 or r / 100 not in _RATES:
        raise ValueError("Unexpected rate")
    base = 100 - 2 * r
    parity = np.array([100 - 4 * r, 4 * r - 100])[:, None]
    terms = []
    for d in (1, 2, 3):
        numerator = (
            100**d
            + base**d * np.array([2, 0, 0, -2])
            + parity**d * np.array([1, -1, -1, 1])
        )
        if np.any(numerator < 0):
            raise ArithmeticError("Negative transition mass")
        np.testing.assert_array_equal(numerator.sum(1), 4 * 100**d)
        terms.append(numerator / (4 * 100**d))
    np.testing.assert_array_equal(terms[1][0], terms[1][1])
    return np.stack(terms)


def _schedule():
    t = np.arange(1, 65)
    sparse = np.isin(t % 8, [1, 3, 5, 0])
    odd = t % 2 == 1
    offset = np.isin(t % 4, [2, 3])
    table = np.column_stack(
        [sparse, sparse, sparse, odd, ~odd, offset, ~offset, sparse]
    )
    np.testing.assert_array_equal(table.reshape(32, 2, 8).sum(1), 1)
    return table


def decisions(start, truth, rate, cause):
    audit = _schedule()
    s, n = truth.shape[:2]
    ledger = np.concatenate([start[:, :, None], truth], axis=2)
    code = 2 * ledger[..., 0] + ledger[..., 1]
    law = np.stack([_likelihood(p) for p in rate])
    rows = np.arange(s)[:, None]
    pick = np.empty((s, n, 64, 8, 2), np.int8)
    reverse = np.zeros((s, n, 64, 8), bool)
    ticks = np.arange(1, 65)
    for m, schedule in enumerate(audit.T):
        last = np.maximum.accumulate(ticks * schedule)
        pick[:, :, :, m] = ledger[:, :, last]
        if m == 2:
            continue
        if m == 7:
            # Count only steps strictly after the last observation.
            prefix = np.pad((cause == 0).cumsum(1), ((0, 0), (1, 0)))
            reverse[..., 7] = ((prefix[:, 1:] - prefix[:, last]) % 2)[:, None]
            continue
        posterior = np.full((s, n, 2), 0.5)
        prev = 0
        for t in ticks[schedule]:
            delta = code[:, :, prev] ^ code[:, :, t]
            likelihood = law[:, t - prev - 1].transpose(0, 2, 1)[rows, delta]
            prior = posterior if m == 1 else (15 * posterior + 0.5) / 16
            joint = likelihood * prior
            total = joint.sum(2, keepdims=True)
            if np.any(total <= 0):
                raise ArithmeticError("Impossible observation")
            posterior = joint / total
            # Only the immediate unobserved successor may be inverted.
            if t < 64 and not schedule[t]:
                reverse[:, :, t, m] = posterior[..., 0] > 0.5 + 1e-12
            prev = t
    return {"pick": pick, "reverse": reverse, "audit": audit}


def verify(x, z, y):
    start = _binary(z["start"], (48, 512, 2))
    truth = _binary(z["truth"], (48, 512, 64, 2))
    cause = _binary(z["cause"], (48, 64))
    rate = np.asarray(z["rate"])
    np.testing.assert_allclose(rate, np.repeat(_RATES, 8), atol=1e-12, rtol=0)
    patterns = np.stack(
        [a ^ (np.arange(64) >= t) for t in (64, 32, 25, 39) for a in (0, 1)]
    )
    np.testing.assert_array_equal(cause, np.tile(patterns, (6, 1)))
    _check({"audit": z["audit"]}, {"audit": _schedule()})
    if np.shape(z["pick"]) != (48, 512, 64, 8, 2) or np.shape(z["reverse"]) != (
        48,
        512,
        64,
        8,
    ):
        raise ValueError("Unexpected policy shape")
    blocks = []
    for j in range(0, 48, 8):
        i = slice(j, j + 8)
        fresh = decisions(start[i], truth[i], rate[i], cause[i])
        for k in ("pick", "reverse"):
            _check({k: z[k][i]}, {k: fresh[k]})
        blocks.append(recount(x, truth[i], fresh["pick"], fresh["reverse"]))
    metrics = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report():
    import rtm_repair_memoselective_data as src
    import rtm_repair_memosparse_policy as p

    x = p.io.load(src.file(7722, "policy"), p.PINS[7722])
    z = p.io.load(p.file(7734, "policy"), p.PINS[7734])
    y = p.io.load(p.file(7735, "score"), p.PINS[7735])
    return {
        "run": 7736,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7722, 7734, 7735)],
        "layout": "Recompute interval probabilities from binary character eigenvalues. Replay eight schedules and independently recount stored versions, parity and readout accuracy for all 48 conditions.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memosparse_policy as p

    p.io.save(p.file(7736, "verify"), *report())
