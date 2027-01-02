"""R7677. Learn association only from conflicts resolved within a fixed paired budget."""

import numpy as np
import rtm_repair_memosymmetry_data as src
import rtm_repair_memotransfer_policy as prior

io, PINS = src.io, src.PINS
REG = "f3e009768261ef7c79e4b1cf4693c501a1931766"
METHODS = (
    "paired learning",
    "paired coin",
    "fixed coin",
    "paired same",
    "paired opposite",
    "paired known",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopartial-{label}.json"


DEST = file(7677, "policy")


def observable(match):
    """Joint counts of all four source bits and a chosen trusted response."""
    if match not in (0, 1):
        raise ValueError("Use endpoints of the affine mixture")
    risk = prior.prior.RISK
    states = np.array([[match, 1 - match], [1 - match, match]])
    counts = risk.T @ states @ risk
    single = np.zeros((2, 16, 2), np.int64)
    double = np.zeros((16, 4), np.int64)
    for w1, w2, x, y in np.ndindex(2, 2, 4, 4):
        seen = ((3 * w1 ^ x) << 2) | (3 * w2 ^ y)
        single[0, seen, w1] += counts[x, y]
        single[1, seen, w2] += counts[x, y]
        double[seen, 2 * w1 + w2] += counts[x, y]
    if not (single.sum((1, 2)) == 80000).all() or double.sum() != 80000:
        raise ArithmeticError("Lost state")
    return single, double


def allocate(first, second):
    if not (0 <= first <= 2 and 0 <= second <= 2):
        raise ValueError("Invalid conflict count")
    return first if abs(first - second) == 2 else 1


def policy(events):
    base = prior.decisions(events)
    c = base["conflict"].astype(int)
    n = (c[:, None] + c[None, :]).ravel()
    first = np.array([[allocate(i, j) for j in n] for i in n])
    np.testing.assert_array_equal(first + first.T, 2)
    sign = base["score"].ravel()
    learned = np.where(
        first == 2, sign[:, None], np.where(first == 0, sign[None, :], 0)
    )
    history = np.zeros((9, 3, 17))
    history[0, :, 8] = 1
    weight = base["weight"].reshape(3, 16)
    batch = weight[:, :, None] * weight[:, None, :]
    update = np.stack([batch[:, learned == s].sum(1) for s in (-1, 0, 1)], 1)
    for step in range(8):
        for q in range(3):
            history[step + 1, q] = np.convolve(history[step, q], update[q], mode="same")
    np.testing.assert_allclose(history.sum(-1), 1, atol=1.0e-12, rtol=0)
    single, double = map(np.stack, zip(observable(0), observable(1), strict=True))
    np.testing.assert_array_equal(single[0], single[1])
    if np.array_equal(double[0], double[1]):
        raise ValueError("No identification by paired checks")
    return {
        "events": events,
        "checkLeft": base["checkLeft"],
        "repeatCorrect": base["repeatCorrect"],
        "conflict": base["conflict"],
        "follow": base["follow"],
        "first": first,
        "learned": learned,
        "history": history,
        "update": update,
        "single": single,
        "double": double,
        "batch": batch,
        "methods": np.asarray(METHODS),
    }


def report():
    d = io.load(src.DEST, PINS[7671])
    events = prior.prior.observations(d, src.factories())
    return {
        "run": 7677,
        "registration": REG,
        "sources": [PINS[7671]],
        "layout": "Two cases per batch, four cheap calls and two trusted replies. Audit scores change only on a double check. History indexed by completed batches, reliability and signed score plus eight. Single and double observation counts at q=0 and q=1.",
    }, policy(events)


if __name__ == "__main__":
    io.save(DEST, *report())
