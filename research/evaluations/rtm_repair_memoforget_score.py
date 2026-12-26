"""R7681. Expected restoration after reversals with pre-update evidence."""

import numpy as np
import rtm_repair_memoforget_policy as p
import rtm_repair_memopartial_score as old

io, PINS = p.io, p.PINS
LOCK = "216a83586f00d4029f4ebb3a623156c434dec180bbffcad74d3de06dfe26a4da"
COMMIT = "043006f1f95e054e420e1bacf5dd96e19528f9a2"
DEST = p.file(7681, "score")


def transitions(q, r, restore):
    rows = []
    lag = []
    eight = []
    for n, seq in enumerate(q):
        starts = np.flatnonzero(np.diff(seq) != 0) + 1
        if not starts.size:
            continue
        for a, b in zip(starts, [*starts[1:], len(seq)], strict=True):
            ok = (r[n, a:b] - 0.5) * np.sign(seq[a] - 0.5) > 1.0e-12
            rows.append([n, a, b])
            lag.append(np.where(ok.any(0), ok.argmax(0), -1))
            eight.append(restore[n, a : a + 8].mean(0))
    return np.array(rows), np.array(lag), np.array(eight)


def evaluate(x, z, ledger):
    np.testing.assert_array_equal(z["update"], ledger["update"])
    rates = z["followRate"]
    # In each regime, interpolate over the two actions using the history
    # before observing this pair. Both actions share the audit assignment.
    static = old.outcomes(ledger)[0][0, 0]
    same = static[z["index"], 3]
    other = static[z["index"], 4]
    errors = (
        rates[..., None] * same[:, :, None] + (1 - rates[..., None]) * other[:, :, None]
    )
    np.testing.assert_allclose(errors.sum(-1), 1.0, rtol=0, atol=1.0e-12)
    restore = errors[..., 0]
    parity = restore + errors[..., 3]
    vote = x["vote"]
    if vote.shape != (2, 64, 8, 4, 20) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid responses")
    target = np.array(
        [
            [1 - 2 * (l ^ r ^ a ^ b) for a, b in np.ndindex(2, 2)]
            for _, l, r in np.ndindex(2, 2, 2)
        ]
    )
    readings = []
    for e in range(4):
        observed = vote[:, :, :, np.arange(4) ^ e, :]
        readings.append(
            ((1 + observed * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        )
    response = np.einsum("sme,ebv->smbv", errors.mean(1), np.stack(readings))
    spans, lag, eight = transitions(z["q"], rates, restore)
    windows = restore.reshape(5, 16, 8, 6).mean(2)
    total = restore.mean(1)
    reversal = restore[1, 64:].mean(0)
    last = windows[1, -1]
    differences = np.stack([total[0], total[1], reversal])
    differences = differences[:, :1] - differences
    passed = (
        reversal[0] - reversal[1] >= 0.001 - 1.0e-12
        and total[0, 0] - total[0, 1] >= -0.002 - 1.0e-12
        and (total[1:3, 0] >= total[1:3, 4] - 1.0e-12).all()
        and last[0] > last[4] + 1.0e-12
    )
    return {
        "followRate": rates,
        "restore": restore,
        "parity": parity,
        "response": response,
        "spans": spans,
        "lag": lag,
        "eight": eight,
        "windows": windows,
        "total": total,
        "reversal": reversal,
        "differences": differences,
        "passed": np.array(passed),
    }


def report():
    if LOCK != PINS[7680]:
        raise ValueError("Policy changed")
    src = p.prior.src
    return {
        "run": 7681,
        "registration": p.REG,
        "sources": [PINS[7674], PINS[7677], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Scenario, pair, method. Differences are cap minus each method in stable, one switch, and post-switch. Span rows are schedule, start inclusive, end exclusive. Lag counts completed pairs since switch, -1 if never. Eight uses decisions from the first eight changed pairs. Response averages the schedule over 128 pairs.",
    }, evaluate(
        io.load(src.file(7674, "policy"), PINS[7674]),
        io.load(p.DEST, LOCK),
        io.load(p.prior.DEST, PINS[7677]),
    )


if __name__ == "__main__":
    io.save(DEST, *report())
